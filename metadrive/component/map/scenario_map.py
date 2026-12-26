import logging

import numpy as np

from metadrive.component.map.base_map import BaseMap
from metadrive.component.road_network.edge_road_network import EdgeRoadNetwork
from metadrive.component.scenario_block.scenario_block import ScenarioBlock
from metadrive.type import MetaDriveType
from metadrive.scenario.scenario_description import ScenarioDescription


class ScenarioMap(BaseMap):
    def __init__(self, map_index, random_seed=None, need_lane_localization=True):
        self.map_index = map_index
        self.need_lane_localization = need_lane_localization
        super(ScenarioMap, self).__init__(dict(id=self.map_index), random_seed=random_seed)

    def show_coordinates(self):
        lanes = [lane_info.lane for lane_info in self.road_network.graph.values()]
        self.engine.show_lane_coordinates(lanes)

    def _generate(self):
        block = ScenarioBlock(
            block_index=0,
            global_network=self.road_network,
            random_seed=0,
            map_index=self.map_index,
            need_lane_localization=self.need_lane_localization
        )
        block.construct_block(self.engine.worldNP, self.engine.physics_world, attach_to_world=True)
        self.blocks.append(block)

    def play(self):
        # For debug
        for b in self.blocks:
            b._create_in_world(skip=True)
            b.attach_to_world(self.engine.worldNP, self.engine.physics_world)
            b.detach_from_world(self.engine.physics_world)

    @property
    def road_network_type(self):
        return EdgeRoadNetwork

    def destroy(self):
        self.map_index = None
        super(ScenarioMap, self).destroy()

    def __del__(self):
        logging.debug("Map is Released")

    def get_boundary_line_vector(self, interval):
        ret = {}
        for lane_id, data in self.blocks[-1].map_data.items():
            type = data.get("type", None)
            map_feat_id = str(lane_id)
            if MetaDriveType.is_road_line(type):
                if len(data[ScenarioDescription.POLYLINE]) <= 1:
                    continue
                if MetaDriveType.is_broken_line(type):
                    ret[map_feat_id] = {
                        "type": MetaDriveType.LINE_BROKEN_SINGLE_YELLOW
                        if MetaDriveType.is_yellow_line(type) else MetaDriveType.LINE_BROKEN_SINGLE_WHITE,
                        "polyline": np.asarray(data[ScenarioDescription.POLYLINE])
                    }
                else:
                    ret[map_feat_id] = {
                        "polyline": np.asarray(data[ScenarioDescription.POLYLINE]),
                        "type": MetaDriveType.LINE_SOLID_SINGLE_YELLOW
                        if MetaDriveType.is_yellow_line(type) else MetaDriveType.LINE_SOLID_SINGLE_WHITE
                    }
            elif MetaDriveType.is_road_edge(type):
                ret[map_feat_id] = {
                    "polyline": np.asarray(data[ScenarioDescription.POLYLINE]),
                    "type": MetaDriveType.BOUNDARY_LINE
                }
            elif type == MetaDriveType.LANE_SURFACE_STREET:
                continue
        return ret

    def get_map_features(self, interval=2):
        """
        TODO LQY: Consider removing it as I prefer a resampled one
        """
        map_features = super(ScenarioMap, self).get_map_features(interval=interval)

        # Adding the information stored in original data to here
        original_map_features = self.engine.data_manager.get_scenario(self.map_index)["map_features"]

        for map_feat_key, old_map_feat in original_map_features.items():

            if map_feat_key not in map_features:
                # Discard the data for those map features that are not reconstructed by MetaDrive.
                pass

            else:
                # This map features are in both original data and current data.
                # We will check if in original data this map features contains some useful metadata.
                # If so, copied it to the new data.
                if "speed_limit_kmh" in old_map_feat:
                    map_features[map_feat_key]["speed_limit_kmh"] = old_map_feat["speed_limit_kmh"]
                if "speed_limit_mph" in old_map_feat:
                    map_features[map_feat_key]["speed_limit_mph"] = old_map_feat["speed_limit_mph"]

        return map_features
