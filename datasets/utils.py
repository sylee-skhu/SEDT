from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True


def load_image(path):
    return Image.open(path).convert('RGB')
