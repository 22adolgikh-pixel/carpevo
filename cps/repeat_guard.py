"""Experimental, opt-in protection against a saturated multi-template result."""
from cps import repeat_rerank as rr


def guarded_repeats(image, seed, **options):
    """Keep both result sets separate. The UI may offer the joint result on demand.

    Primary is the first template, as in Studio. Additional known boxes remain
    excluded during recovery. Precomputed embeddings are bound to a candidate
    list, so never reuse them across searches.
    """
    joint = rr.find_hybrid_repeats(image, seed, **options)
    limit = int(options.get('limit', 80))
    others = list(options.get('boxes') or ()) + list(options.get('variant_boxes') or ())
    if (limit <= 0 or len(joint['cands']) < limit or
            any(options.get(k) is not None for k in ('exemplar_embs', 'cand_embs')) or
            not any(rr.RE.box_iou(seed, b) < .92 for b in others)):
        return joint
    primary = dict(options, boxes=[seed], variant_boxes=[],
                   ref_ids=(options.get('ref_ids') or [])[:1],
                   exclude=list(options.get('exclude', ())) + others)
    retry = rr.find_hybrid_repeats(image, seed, **primary)
    if not retry['cands'] or len(retry['cands']) >= limit:
        return joint
    return dict(retry, alternate_joint=joint, review_reason='multi_template_limit')
