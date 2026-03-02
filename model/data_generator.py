import os
import numpy as np
from tqdm import tqdm
from skimage.transform import resize
from PIL import Image


def get_data(path: str,
             im_height: str,
             im_width: str,
             im_channel: str,
             train=True):
    """
    Function to get data from tiff images to numpy arrays
    :param path: Path to the dataset folder
    :param im_height: input height size
    :param im_width: input width size
    :param im_channel: input channel size
    :param train: flag for train or predict
    :return: list of numpy images and masks
    """
    # fetch ids of image inputs in folder
    ids = next(os.walk(path + "/images"))[2]
    # create zero-based numpy arrays for copy real the image
    image_arrays = np.zeros((len(ids), im_height, im_width, 1), dtype=np.float32)
    mask_arrays = np.zeros((len(ids), im_height, im_width, 1), dtype=np.float32)
    print('Getting and resizing images ... ')
    for n, id_ in tqdm(enumerate(ids), total=len(ids)):
        # Load image by keras
        if '.aux.xml' in id_:
            continue
        x_img = Image.open(path + '/images/' + id_)
        x_img = np.array(x_img)
        x_img = resize(x_img, (im_height, im_width, im_channel), mode='constant', preserve_range=True)
        # Copy and save squeezed image
        image_arrays[n, ..., 0] = x_img.squeeze() / 255
        # Load masks if training phase
        if train:
            # Load mask by keras
            mask = Image.open(path + '/masks/' + id_)
            mask = np.array(mask)
            mask = resize(mask, (im_height, im_width, im_channel), mode='constant', preserve_range=True)
            # create zero-based numpy arrays for copy real the and mask
            mask_arrays[n] = mask / 255
    print('Done!')
    if train:
        return image_arrays, mask_arrays
    return image_arrays


if __name__ == '__main__':
    x, y = get_data(r'C:\Users\DN Tuyen\Documents\workspace\psounet\dataset\TrainingDataset', train=True)
    print(x.shape, y.shape)
