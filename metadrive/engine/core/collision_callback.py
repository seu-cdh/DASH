from metadrive.constants import MetaDriveType
from metadrive.utils.utils import get_object_from_node


def collision_callback(contact):
    """
    All collision callback should be here, and a notify() method can turn it on
    It may lower the performance if overdone
    """

    # now it only process BaseVehicle collision
    node0 = contact.getNode0()
    node1 = contact.getNode1()

    nodes = [node0, node1]
    another_nodes = [node1, node0]
    for i in range(2):
        if nodes[i].hasPythonTag(MetaDriveType.VEHICLE):
            try:
                obj_1 = get_object_from_node(nodes[i])
                obj_2 = get_object_from_node(another_nodes[i])
            except KeyError:
                # Real-data scenes can occasionally keep stale Bullet contact
                # nodes after the Python object registry has been updated.
                # Ignore that contact instead of aborting the whole rollout.
                continue
            if obj_1 is None:
                continue
            another_node_name = another_nodes[i].getName()
            # crash vehicles
            if another_node_name == MetaDriveType.VEHICLE:
                obj_1.crash_vehicle = True
            # crash objects
            elif MetaDriveType.is_traffic_object(another_node_name):
                if not obj_2.crashed:
                    obj_1.crash_object = True
                    if obj_2.COST_ONCE:
                        obj_2.crashed = True
            # collision_human
            elif another_node_name in [MetaDriveType.CYCLIST, MetaDriveType.PEDESTRIAN]:
                obj_1.crash_human = True
            # crash invisible wall or building
            elif another_node_name in [MetaDriveType.INVISIBLE_WALL, MetaDriveType.BUILDING]:
                obj_1.crash_building = True
