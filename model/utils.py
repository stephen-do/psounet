import numpy as np
from copy import deepcopy

try:
    # Python 2 module
    from itertools import izip_longest as zip_longest
except ImportError:
    # Python 3 module
    from itertools import zip_longest


def add_conv2d_block_left(layers, n_conv_inblock_max, n_filters):
    """

    :param layers:
    :param n_conv_inblock_max:
    :param n_filters:
    :return:
    """
    n_conv_inblock = np.random.randint(2, n_conv_inblock_max)
    # append conv2d block into the current layer
    list_conv = np.ones((n_conv_inblock, 2)).astype(int)
    for i in range(n_conv_inblock):
        list_conv[i, 1] = n_filters
    layers.append({"type": "conv_block", "list": list_conv, \
                   "n_conv": n_conv_inblock, "n_filters": n_filters})

    return layers


def add_pool_block(layers, max_pool_layers):
    """

    :param layers:
    :param max_pool_layers:
    :return:
    """
    pool_layers = np.random.randint(1, max_pool_layers)
    layers.append({"type": "pool_block", "list": np.ones(pool_layers).astype(int), "n_pool": pool_layers})
    return layers


def differencePoolBlock(p1, p2):
    """

    :param p1:
    :param p2:
    :return:
    """
    # block = layers[i] is dict
    block_diff = p2
    if p1["n_pool"] == p2["n_pool"]:
        block_diff["list"] = np.zeros(p2["n_pool"])
    elif p1["n_pool"] > p2["n_pool"]:
        add = np.ones(p1["n_pool"] - p2["n_pool"])
        block_diff["pool"] = np.zeros(p2["n_pool"])
        block_diff["list"] = np.append(block_diff["list"], add)
        block_diff["n_pool"] += (p1["n_pool"] - p2["n_pool"])
    else:
        block_diff["list"] = np.zeros(p1["n_pool"])
        sub = np.zeros(p2["n_pool"] - p1["n_pool"]) - np.ones(p2["n_pool"] - p1["n_pool"])
        block_diff["list"] = np.append(block_diff["list"], sub)
        block_diff["n_pool"] -= (p2["n_pool"] - p1["n_pool"])
    return block_diff


def differenceConvBlock(b1, b2):
    """

    :param b1:
    :param b2:
    :return:
    """
    block_diff = {}
    if b1["list"].shape[0] == b2["list"].shape[0]:
        block_diff = deepcopy(b2)
        for i in range(b2["list"].shape[0]):
            block_diff["list"][i, 0] = 0
    elif b1["list"].shape[0] > b2["list"].shape[0]:
        block_diff = deepcopy(b1)
        block_diff["n_filters"] = 0
        for i in range(b1["list"].shape[0]):
            if i < b2["list"].shape[0]:
                block_diff["list"][i, 0] = 0
                block_diff["list"][i, 1] = b2["list"][i, 1]
    else:
        block_diff = deepcopy(b2)
        block_diff["n_filters"] = 0
        for i in range(b1["list"].shape[0]):
            if i < b1["list"].shape[0]:
                block_diff["list"][i, 0] = 0
                block_diff["list"][i, 1] = b2["list"][i, 1]
            else:
                block_diff["list"][i, 0] = -1
    return block_diff


def differenceLeftLayer(layer1, layer2):
    """

    :param layer1:
    :param layer2:
    :return:
    """
    difference = []

    for i in range(len(layer1)):
        if i % 2 == 0:
            difference.append(differenceConvBlock(layer1[i], layer2[i]))
        else:
            difference.append(differencePoolBlock(layer1[i], layer2[i]))
    keep_all_layers = True
    for j in range(len(difference)):
        if j % 2 == 0:
            if difference[j]["list"].shape[0] != layer2[j]["list"].shape[0]:
                keep_all_layers = False
                break
        else:
            if difference[j]["n_pool"] != layer2[j]["n_pool"]:
                keep_all_layers = False
                break
    return difference, keep_all_layers


def computeVelocity(gBest, pBest, p, Cg):
    """

    :param gBest:
    :param pBest:
    :param p:
    :param Cg:
    :return:
    """
    diff_pBest, keep_all_pBest = differenceLeftLayer(pBest, p)
    diff_gBest, keep_all_gBest = differenceLeftLayer(gBest, p)

    velocity = deepcopy(diff_gBest)

    # First, verify if the general architecture is the same in both difference
    if keep_all_pBest == True and keep_all_gBest == True:
        for i in range(len(p)):
            if i % 2 != 0:
                continue
            else:
                for z in range(velocity[i]["n_conv"]):
                    if np.random.uniform() > Cg:
                        velocity[i]["list"][z] = pBest[i]["list"][z]
                    else:
                        continue

    else:
        # Compute the velocity only between the convolution blocks and pooling blocks
        for i in range(len(velocity)):
            if i % 2 != 0:
                for j in range(velocity[i]["n_pool"]):
                    if np.random.uniform() > Cg:
                        velocity[i]["list"][j] = diff_pBest[i]["list"][j]
                    else:
                        continue
            else:
                # for z in range(velocity[i]["list"].shape[0]):
                #     if np.random.uniform() > Cg:
                #         velocity[i]["list"][z,0] = diff_pBest[i]["list"][z,0]
                #         velocity[i]["list"][z,1] = diff_pBest[i]["list"][z,1]
                #     else:
                #         continue
                if diff_gBest[i]["n_conv"] >= diff_pBest[i]["n_conv"]:
                    for z in range(diff_gBest[i]["list"].shape[0]):
                        if z < diff_pBest[i]["n_conv"]:
                            if np.random.uniform() > Cg:
                                velocity[i]["list"][z, 0] = diff_pBest[i]["list"][z, 0]
                                velocity[i]["list"][z, 1] = diff_pBest[i]["list"][z, 1]
                            else:
                                continue
                else:
                    for z in range(diff_pBest[i]["list"].shape[0]):
                        if z < diff_gBest[i]["n_conv"]:
                            if np.random.uniform() > Cg:
                                velocity[i]["list"][z, 0] = diff_pBest[i]["list"][z, 0]
                                velocity[i]["list"][z, 1] = diff_pBest[i]["list"][z, 1]
                            else:
                                continue
                        else:
                            if np.random.uniform() > Cg:
                                velocity[i]["list"] = np.insert(velocity[i]["list"], z, [diff_pBest[i]["list"][z, 0],
                                                                                         diff_pBest[i]["list"][z, 1]],
                                                                axis=0)
                            else:
                                continue
    return velocity


def updateLeftLayer(p, velocity):
    """

    :param p:
    :param velocity:
    :return:
    """
    new_p = []

    for comb in zip_longest(p, velocity):
        if comb[0]["type"] == "pool_block":
            for i in range(len(comb[1]["list"])):
                if comb[1]["list"][i] == 0:
                    comb[0]["list"][i] = 1
                elif comb[1]["list"][i] == -1:
                    comb[0]["list"] = np.delete(comb[0]["list"], (i), axis=0)
                else:
                    continue
        else:
            comb[0]["list"] = np.ones((comb[1]["list"].shape)).astype(int)
            temp = 0
            for j in range(comb[0]["list"].shape[0]):
                if comb[1]["list"][j, 0] == 0:
                    comb[0]["list"][j, 1] = comb[1]["list"][j, 1]
                elif comb[1]["list"][j, 0] == -1:
                    comb[0]["list"] = np.delete(comb[0]["list"], (j - temp), axis=0)
                    temp += 1
                else:
                    comb[0]["list"][j, 1] = comb[1]["list"][j, 1]
        new_p = p
    return new_p
