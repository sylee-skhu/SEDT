from .sedt import SEDT

ARCHS = {
    'SEDT_T': dict(embed_dim=16),
    'SEDT_S': dict(embed_dim=32),
    'SEDT_B': dict(embed_dim=32, depths=(1, 2, 8, 8, 2, 8, 8, 2, 1)),
}


def create_model(args):
    if args.ARCH not in ARCHS:
        raise ValueError(f'Unknown ARCH: {args.ARCH}. Available: {", ".join(ARCHS)}')
    options = {key.lower(): value for key, value in getattr(args, 'MODEL_KWARGS', {}).items()}
    return SEDT(**{**ARCHS[args.ARCH], **options})
