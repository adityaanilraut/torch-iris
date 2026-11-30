"""Query the Windows OpenCL ICD for the physical Iris Xe's performance limits."""

import ctypes as C
import json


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


if __name__ == "__main__":
    print(json.dumps(capabilities(), indent=2))
