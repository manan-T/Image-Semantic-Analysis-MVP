from drshym.ingest.schema import DrShymRecord


def test_schema_roundtrip():
    rec = DrShymRecord(
        image_id="id-123",
        domain="medical",
        modality="xray",
        crs=None,
        pixel_spacing=[0.7, 0.7],
        channel_schema="L",
        shape=[1024, 1024],
        dtype="uint8",
        provenance={"path": "/tmp/a.dcm", "loader": "dicom_loader@0.1.0"},
        label_set=["lesion"],
    )
    d = rec.model_dump()
    rec2 = DrShymRecord(**d)
    assert rec2.domain == "medical"
    assert rec2.shape == [1024, 1024]
