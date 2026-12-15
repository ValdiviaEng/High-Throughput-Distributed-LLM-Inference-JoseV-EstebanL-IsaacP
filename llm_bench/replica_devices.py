"""Map allocated numeric CUDA device IDs to the observed GPU UUID inventory."""


def allocated_devices(visible, inventory):
    ids = visible.split(",") if visible else []
    if len(ids) != 2 or any(not item.isascii() or not item.isdecimal() for item in ids):
        raise ValueError("two numeric CUDA_VISIBLE_DEVICES IDs are required")
    if len(set(ids)) != 2:
        raise ValueError("allocated CUDA device IDs must be distinct")
    devices = {}
    for line in inventory.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if len(fields) != 2 or not fields[0].isascii() or not fields[0].isdecimal():
            raise ValueError("invalid nvidia-smi index/UUID inventory")
        if fields[0] in devices or not fields[1].startswith("GPU-"):
            raise ValueError("invalid or duplicate GPU inventory entry")
        devices[fields[0]] = fields[1]
    try:
        result = [(device_id, devices[device_id]) for device_id in ids]
    except KeyError as exc:
        raise ValueError("allocated device ID absent from GPU inventory") from exc
    if len({uuid for _, uuid in result}) != 2:
        raise ValueError("allocated devices do not map to distinct GPU UUIDs")
    return result
