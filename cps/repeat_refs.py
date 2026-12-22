def _variant_refs(boxes, variant_boxes, ref_ids):
    """Studio sends IDs for boxes (including seed), then IDs for variants.
    Use the original offsets even if deduplication later drops some boxes.
    """
    offset = len(boxes) if boxes else 1
    for i, box in enumerate(variant_boxes or (), start=offset):
        yield box, str(ref_ids[i]) if ref_ids and i < len(ref_ids) else ""
