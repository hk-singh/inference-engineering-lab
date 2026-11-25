from lab.specs import lookup


def test_lookup_matches_modal_device_names():
    assert lookup("NVIDIA L4").name == "L4"
    assert lookup("NVIDIA A10G").name == "A10"
    assert lookup("NVIDIA H100 80GB HBM3").name == "H100"
    assert lookup("NVIDIA H100 PCIe").name == "H100 PCIe"
    assert lookup("NVIDIA A100-SXM4-80GB").name == "A100-SXM4-80GB"
    assert lookup("Tesla T4").name == "T4"
    assert lookup("cpu") is None


def test_h100_ops_per_byte_matches_book():
    # The book quotes ~295 for H100 FP16 (989 TFLOPS / 3.35 TB/s).
    assert round(lookup("NVIDIA H100 80GB HBM3").ops_per_byte) == 295
