# cython: language_level=3
"""Raster and polyline features for the 224 by 224 motion prior."""
import numpy as np
cimport numpy as np
from libc.math cimport sin, cos, sqrt

cdef np.float32_t get_dis_point(np.float32_t a, np.float32_t b):
    return sqrt(a * a + b * b)

cdef int _raster_float_to_int(float a, int is_y, float scale):
    if not is_y:
        return int(a * scale + 10000 + 0.5) - 10000 + 112
    else:
        return int(a * scale + 10000 + 0.5) - 10000 + 56

cdef int _in_image(int x, int y):
    return 0 <= x < 224 and 0 <= y < 224

cdef float _raster_int_to_float(int a, int is_y, float scale):
    if not is_y:
        return (a - 112) / scale
    else:
        return (a - 56) / scale

def get_roads(decoded_example, normalizer, args):
    cdef:
        np.float32_t x = normalizer.x, y = normalizer.y, yaw = normalizer.yaw
        np.float32_t cos_ = cos(yaw), sin_ = sin(yaw)
        int i, j, k, now, len_vectors = 0, polyline_num = 0, max_vector_num = 10000
        int max_point_num = 2500, max_lane_num = 1000, lane_id
        np.ndarray[np.float32_t, ndim=2] xyz = decoded_example['roadgraph_samples/xyz'].copy()
        np.ndarray[int, ndim=1] type = decoded_example['roadgraph_samples/type'].astype(np.int32)
        np.ndarray[int, ndim=1] id = decoded_example['roadgraph_samples/id'].astype(np.int32)
        np.ndarray[int, ndim=1] lane_id_2_length = np.zeros(max_lane_num, dtype=np.int32)
        np.ndarray[int, ndim=2] lane_id_2_point_ids = np.zeros([max_lane_num, max_point_num], dtype=np.int32)
        np.ndarray[np.float32_t, ndim=2] vectors = np.zeros([max_vector_num, 128], dtype=np.float32)
        np.ndarray[int, ndim=2] polyline_spans = np.zeros([max_vector_num, 2], dtype=np.int32)
        np.ndarray[np.float32_t, ndim=2] goals_2D = np.zeros([224 * 224, 2], dtype=np.float32)
        np.ndarray[np.int8_t, ndim=3] image = args.image
        np.float32_t visible_y = 30.0, max_dis = 80.0, scale = 0.03, t_float
        int num_points = xyz.shape[0], length, stride = 10, start, cur, t, c
        int x_int, y_int, raster_scale = 1, goals_2D_len = 0
        float x_float, y_float

    for i in range(num_points):
        xyz[i, 0] -= x
        xyz[i, 1] -= y
        xyz[i, 0], xyz[i, 1] = xyz[i, 0] * cos_ - xyz[i, 1] * sin_, xyz[i, 0] * sin_ + xyz[i, 1] * cos_
        if get_dis_point(xyz[i, 0], xyz[i, 1] - visible_y) < max_dis:
            lane_id = id[i]
            if not 0 <= lane_id < max_lane_num or lane_id_2_length[lane_id] >= max_point_num:
                raise ValueError("Lane exceeds motion prior limits")
            lane_id_2_point_ids[lane_id, lane_id_2_length[lane_id]] = i
            lane_id_2_length[lane_id] += 1

    # Goal order matches the flattened raster used by the decoder.
    for i in range(224):
        x_float = _raster_int_to_float(i, 0, raster_scale)
        for j in range(224):
            y_float = _raster_int_to_float(j, 1, raster_scale)
            goals_2D[goals_2D_len, 0], goals_2D[goals_2D_len, 1] = x_float, y_float
            goals_2D_len += 1

    for i in range(max_lane_num):
        length = lane_id_2_length[i]
        start = len_vectors
        if length > 0:

            for j in range(length):
                now = lane_id_2_point_ids[i, j]
                x_int = _raster_float_to_int(xyz[now, 0], 0, raster_scale)
                y_int = _raster_float_to_int(xyz[now, 1], 1, raster_scale)
                assert 0 <= type[now] < 20
                if _in_image(x_int, y_int):
                    image[x_int, y_int, 40 + type[now]] = 1

            for c in range((length + stride - 1) // stride):
                j = c * stride

                now = lane_id_2_point_ids[i, j]

                cur = 0
                for k in range(stride + 2):
                    t = lane_id_2_point_ids[i, min(j + k, length - 1)]
                    vectors[len_vectors, cur + 2 * k + 0] = xyz[t, 0] * scale
                    vectors[len_vectors, cur + 2 * k + 1] = xyz[t, 1] * scale

                cur = 30
                if type[now] != -1:
                    assert type[now] < 20
                    vectors[len_vectors, cur + type[now]] = 1.0

                cur = 40
                vectors[len_vectors, cur + 0] = j
                t_float = j
                vectors[len_vectors, cur + 1] = t_float / length

                len_vectors += 1
                assert len_vectors < max_vector_num

            polyline_spans[polyline_num, 0], polyline_spans[polyline_num, 1] = start, len_vectors
            polyline_num += 1

    if polyline_num == 0:
        start = len_vectors
        len_vectors += 1
        polyline_spans[polyline_num, 0], polyline_spans[polyline_num, 1] = start, len_vectors
        polyline_num += 1

    return vectors[:len_vectors].copy(), polyline_spans[:polyline_num].copy(), goals_2D


def get_agents(gt_trajectory_, gt_future_is_valid_, tracks_type_, args):
    cdef:
        int i, j, k, len_vectors = 0, polyline_num = 0, agent_num = gt_trajectory_.shape[0]
        int history_frame_num = 11, max_vector_num = 10000
        np.ndarray[np.float32_t, ndim=3] gt_trajectory = gt_trajectory_
        np.ndarray[int, ndim=2] gt_future_is_valid = gt_future_is_valid_.astype(np.int32)
        np.ndarray[int, ndim=1] tracks_type = tracks_type_.astype(np.int32)

        np.ndarray[np.float32_t, ndim=2] vectors = np.zeros([max_vector_num, 128], dtype=np.float32)
        np.ndarray[int, ndim=2] polyline_spans = np.zeros([max_vector_num, 2], dtype=np.int32)

        int start, cur
        np.float32_t scale = 1.0
        np.ndarray[np.int8_t, ndim=3] image = args.image
        int x, y, raster_scale = 1

    for i in range(agent_num):
        start = len_vectors

        for j in range(history_frame_num):
            if not gt_future_is_valid[i, j]:
                for k in range(7):
                    gt_trajectory[i, j, k] = 0.0

        for j in range(history_frame_num):
            if gt_future_is_valid[i, j]:
                x = _raster_float_to_int(gt_trajectory[i, j, 0], 0, raster_scale)
                y = _raster_float_to_int(gt_trajectory[i, j, 1], 1, raster_scale)
                if _in_image(x, y):
                    if i == 0:
                        image[x, y, j] = 1
                    else:
                        image[x, y, j + 20] = 1

        for j in range(history_frame_num - 1):
            cur = 0
            for k in range(2):
                vectors[len_vectors, cur + k] = gt_trajectory[i, j, k] * scale
            for k in range(2, 7):
                vectors[len_vectors, cur + k] = gt_trajectory[i, j, k]

            cur = 20
            for k in range(2):
                vectors[len_vectors, cur + k] = gt_trajectory[i, j + 1, k] * scale
            for k in range(2, 7):
                vectors[len_vectors, cur + k] = gt_trajectory[i, j + 1, k]

            cur = 30
            vectors[len_vectors, cur + 0] = j
            vectors[len_vectors, cur + 1 + j] = 1

            cur = 50
            vectors[len_vectors, cur + 0] = tracks_type[i]
            vectors[len_vectors, cur + 1 + tracks_type[i]] = 1

            len_vectors += 1
            assert len_vectors < max_vector_num

        polyline_spans[polyline_num, 0], polyline_spans[polyline_num, 1] = start, len_vectors
        polyline_num += 1

    return vectors[:len_vectors].copy(), polyline_spans[:polyline_num].copy()


def _get_normalized(np.ndarray[np.float32_t, ndim=3] polygons, np.float32_t x, np.float32_t y, np.float32_t angle):
    cdef:
        np.float32_t cos_, sin_
        int i, n, polygon_idx
    cos_ = cos(angle)
    sin_ = sin(angle)
    n = polygons.shape[1]
    cdef np.ndarray[np.float32_t, ndim=3] new_polygons = np.zeros((polygons.shape[0], n, 2), dtype=np.float32)
    for polygon_idx in range(polygons.shape[0]):
        for i in range(n):
            polygons[polygon_idx, i, 0] -= x
            polygons[polygon_idx, i, 1] -= y
            new_polygons[polygon_idx, i, 0] = polygons[polygon_idx, i, 0] * cos_ - polygons[polygon_idx, i, 1] * sin_
            new_polygons[polygon_idx, i, 1] = polygons[polygon_idx, i, 0] * sin_ + polygons[polygon_idx, i, 1] * cos_
    return new_polygons


def get_normalized(trajectories, normalizer):
    # The native transform translates its input in place.
    return _get_normalized(trajectories.astype(np.float32, copy=True), normalizer.x, normalizer.y, normalizer.yaw)

cdef:
    np.float32_t speed_lower_bound = 1.4, speed_upper_bound = 11.0, speed_scale_lower = 0.5, speed_scale_upper = 1.0

cdef np.float32_t _speed_scale_factor(np.float32_t speed):
    cdef:
        np.float32_t fraction

    if speed < speed_lower_bound:
        return speed_scale_lower
    elif speed > speed_upper_bound:
        return speed_scale_upper
    else:
        fraction = (speed - speed_lower_bound) / (speed_upper_bound - speed_lower_bound)
        return speed_scale_lower + (speed_scale_upper - speed_scale_lower) * fraction

def speed_scale_factor(speed):
    return _speed_scale_factor(speed)
