"""Query the Windows OpenCL ICD for the physical Iris Xe's performance limits."""

import argparse
import ctypes as C
import json
from time import sleep, time


def capabilities():
    opencl = C.WinDLL("OpenCL.dll", winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
    uint, ulong, size, ptr = C.c_uint32, C.c_uint64, C.c_size_t, C.c_void_p
    opencl.clGetPlatformIDs.argtypes = [uint, C.POINTER(ptr), C.POINTER(uint)]
    opencl.clGetDeviceIDs.argtypes = [ptr, ulong, uint, C.POINTER(ptr), C.POINTER(uint)]
    opencl.clGetDeviceInfo.argtypes = [ptr, uint, size, ptr, C.POINTER(size)]

    def check(status):
        if status:
            raise RuntimeError(f"OpenCL error {status}")

    def values(query, kind, missing=-1):
        length = uint()
        status = query(0, None, C.byref(length))
        if status == missing:
            return []
        check(status)
        result = (kind * length.value)()
        check(query(length, result, None))
        return result

    def info(device, param, kind=None):
        count = size()
        status = opencl.clGetDeviceInfo(device, param, 0, None, C.byref(count))
        if status == -30:  # CL_INVALID_VALUE for unsupported optional selectors
            return None
        check(status)
        if kind is None:
            data = C.create_string_buffer(count.value)
            check(opencl.clGetDeviceInfo(device, param, count, data, None))
            return data.value.decode()
        if count.value % C.sizeof(kind):
            raise RuntimeError(f"Unexpected value size for OpenCL selector {param:#x}")
        data = (kind * (count.value // C.sizeof(kind)))()
        check(opencl.clGetDeviceInfo(device, param, count, data, None))
        return data[0] if len(data) == 1 else list(data)

    for platform in values(opencl.clGetPlatformIDs, ptr, missing=-1001):
        for device in values(lambda *args: opencl.clGetDeviceIDs(platform, 4, *args), ptr):
            name = info(device, 0x102B)
            if "iris" not in name.lower() or "xe" not in name.lower():
                continue
            fields = {
                "compute_units": (0x1002, uint), "max_work_group": (0x1004, size),
                "max_work_item_sizes": (0x1005, size), "max_clock_mhz": (0x100C, uint),
                "max_alloc_bytes": (0x1010, ulong), "cache_line_bytes": (0x101D, uint),
                "global_cache_bytes": (0x101E, ulong), "global_memory_bytes": (0x101F, ulong),
                "local_memory_type": (0x1022, uint), "local_memory_bytes": (0x1023, ulong),
                "driver": (0x102D, None), "version": (0x102F, None), "extensions": (0x1030, None),
                "double_fp_config": (0x1032, ulong), "half_fp_config": (0x1033, ulong),
                "native_vector_width_int": (0x1038, uint), "native_vector_width_float": (0x103A, uint),
                "native_vector_width_half": (0x103C, uint), "host_unified_memory": (0x1035, uint),
                "opencl_c": (0x103D, None), "svm_capabilities": (0x1053, ulong),
                "subgroups": (0x4108, size), "fp32_atomic_capabilities": (0x4231, ulong),
                "ip_version_intel": (0x4250, uint), "device_id_intel": (0x4251, uint),
                "slices_intel": (0x4252, uint), "subslices_per_slice_intel": (0x4253, uint),
                "eus_per_subslice_intel": (0x4254, uint), "threads_per_eu_intel": (0x4255, uint),
                "features_intel": (0x4256, ulong),
            }
            result = {key: info(device, *field) for key, field in fields.items()}
            result["extensions"] = sorted(result["extensions"].split())
            return {"name": name, **result}
    raise RuntimeError("Physical Iris Xe OpenCL GPU not found")


def frequency_samples(count):
    """Read the driver's resolved clock and throttle flags via Level Zero Sysman."""
    sysman = C.WinDLL("ze_loader.dll", winmode=0x800)
    handle, uint = C.c_void_p, C.c_uint32

    class FrequencyState(C.Structure):
        _fields_ = [("stype", uint), ("next", handle)] + [
            (name, C.c_double) for name in ("voltage", "request", "tdp", "efficient", "actual")
        ] + [("throttle", uint)]

    class EnergyCounter(C.Structure):
        _fields_ = [("microjoules", C.c_uint64), ("microseconds", C.c_uint64)]

    def status_of(method, *args):
        function = getattr(sysman, method)
        function.restype = uint
        return function(*args)

    def query(method, *args):
        status = status_of(method, *args)
        if status:
            raise RuntimeError(f"{method} returned {status:#x}")

    def enumerate_handles(method, *parents):
        size = uint()
        query(method, *parents, C.byref(size), None)
        if not size.value:
            return []
        values = (handle * size.value)()
        query(method, *parents, C.byref(size), values)
        return [handle(value) for value in values[:size.value]]

    query("zesInit", uint(0))
    devices = [device for driver in enumerate_handles("zesDriverGet")
               for device in enumerate_handles("zesDeviceGet", driver)]
    if len(devices) != 1:
        raise RuntimeError("Sysman clock sampling requires a single Intel graphics device")
    device = devices[0]
    domains = enumerate_handles("zesDeviceEnumFrequencyDomains", device)
    sensors = enumerate_handles("zesDeviceEnumTemperatureSensors", device)
    power_domains = enumerate_handles("zesDeviceEnumPowerDomains", device)
    if len(domains) != 1:
        raise RuntimeError("Sysman clock sampling requires one unambiguous frequency domain")
    samples = []
    for index in range(count):
        if index:
            sleep(1)
        state = FrequencyState(0x1B)  # ZES_STRUCTURE_TYPE_FREQ_STATE
        query("zesFrequencyGetState", domains[0], C.byref(state))
        temperatures = []
        for sensor in sensors:
            value = C.c_double()
            query("zesTemperatureGetState", sensor, C.byref(value))
            temperatures.append(value.value)
        powers = []
        for domain in power_domains:
            counter = EnergyCounter()
            if not status_of("zesPowerGetEnergyCounter", domain, C.byref(counter)):
                powers.append({"microjoules": counter.microjoules, "microseconds": counter.microseconds})
        samples.append({"unix_seconds": time(), "actual_mhz": state.actual, "requested_mhz": state.request,
                        "tdp_limit_mhz": state.tdp, "throttle_flags": state.throttle,
                        "temperatures_c": temperatures, "power_domains": powers})
    return samples


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-frequency", type=int, default=0, metavar="SECONDS")
    args = parser.parse_args()
    if args.sample_frequency < 0:
        parser.error("sample-frequency must be nonnegative")
    print(json.dumps(frequency_samples(args.sample_frequency) if args.sample_frequency else capabilities(), indent=2))
