from .vggperceptual import MultiScaleVGGPerceptualLoss


def create_loss(args):
    return MultiScaleVGGPerceptualLoss(args.LAM, args.LAM_P)
