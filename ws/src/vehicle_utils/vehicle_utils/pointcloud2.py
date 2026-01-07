import numpy as np
from sensor_msgs.msg import PointCloud2, PointField


def dtype_to_fields(dtype):
    """
    This function is a AI written version to convert the numpy dtype to PointField list to be used in PointCloud2 message.
    """
    fields = []
    for name in dtype.names:
        np_field_type, np_field_offset = dtype.fields[name]
        pf = PointField()
        pf.name = name
        pf.offset = np_field_offset
        pf.count = 1

        if np.issubdtype(np_field_type, np.float32):
            pf.datatype = PointField.FLOAT32
        elif np.issubdtype(np_field_type, np.float64):
            pf.datatype = PointField.FLOAT64
        elif np.issubdtype(np_field_type, np.uint32):
            pf.datatype = PointField.UINT32
        elif np.issubdtype(np_field_type, np.uint16):
            pf.datatype = PointField.UINT16
        elif np.issubdtype(np_field_type, np.uint8):
            pf.datatype = PointField.UINT8
        elif np.issubdtype(np_field_type, np.int8):
            pf.datatype = PointField.INT8
        elif np.issubdtype(np_field_type, np.int16):
            pf.datatype = PointField.INT16
        elif np.issubdtype(np_field_type, np.int32):
            pf.datatype = PointField.INT32

        fields.append(pf)
    return fields


def get_type_dict(msg):
    # Hardcoded type dict from LiDAR message
    dtype_dict = {
        "names": ["x", "y", "z", "intensity", "ring", "col", "time", "clusterId"],
        "formats": [
            np.float32,
            np.float32,
            np.float32,
            np.uint8,
            np.uint8,
            np.uint16,
            np.uint16,
            np.uint16,
        ],
        "offsets": [
            0,
            4,
            8,
            16,
            17,
            18,
            20,
            22,
        ],  # Byte Size, dependant on LiDAR driver
        "itemsize": msg.point_step,
    }
    return dtype_dict


def publish_pointcloud(publisher, header, points):
    """Publish a PointCloud2 message from numpy array."""
    new_msg = PointCloud2()
    new_msg.header = header
    new_msg.height = 1
    new_msg.width = points.shape[0]
    new_msg.is_bigendian = False
    new_msg.is_dense = True  # We removed NaNs implicitly by filtering coordinates

    new_msg.fields = dtype_to_fields(points.dtype)

    # preserve the step sizes from the numpy array
    new_msg.point_step = int(points.itemsize)
    new_msg.row_step = new_msg.point_step * new_msg.width

    # Dump the numpy memory directly into the message
    new_msg.data = points.tobytes()

    publisher.publish(new_msg)


def read_lidar_fields(msg: PointCloud2):
    """Use custom functions to convert bytes to numpy array."""
    dtype_dict = get_type_dict(msg)
    points = np.frombuffer(msg.data, dtype=dtype_dict)
    return points
