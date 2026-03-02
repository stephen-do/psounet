import numpy as np
from copy import deepcopy
from model import utils
import keras.backend
from keras.models import Model

import os
import tensorflow as tf

# Hide Tensorflow INFOS and WARNINGS
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'


class Particle:
    def __init__(self,
                 n_left_layer: int,
                 n_conv_inblock_max: int,
                 max_pool_layers: int,
                 input_width: int,
                 input_height: int,
                 input_channels: int,
                 n_filter_max: int):
        """

        :param n_left_layer:
        :param n_conv_inblock_max:
        :param max_pool_layers:
        :param input_width:
        :param input_height:
        :param input_channels:
        :param n_filter_max:
        """
        self.input_width = input_width
        self.input_height = input_height
        self.input_channels = input_channels

        self.max_pool_layers = max_pool_layers

        self.feature_width = input_width
        self.feature_height = input_height

        self.depth = n_left_layer
        self.n_conv_inblock_max = n_conv_inblock_max
        self.n_filter_max = n_filter_max


        self.layers = []
        self.acc = None
        self.vel = []  # Initial velocity
        self.pBest = []

        # Build particle architecture
        self.initialization()

        self.model = None
        self.pBest = deepcopy(self)

    def __str__(self):
        string = ""
        for z in range(len(self.layers)):
            t = z*"\t"
            block_string = np.array2string(self.layers[z]["list"])
            string = string + self.layers[z]["type"] + block_string + " \n " + t

        return string
    def initialization(self):
        """
        Initialize the particles
        :return: None
        """
        out_channel = np.random.randint(20, self.n_filter_max)

        # First layer is always a convolution layer
        self.layers = utils.add_conv2d_block_left(self.layers,self.n_conv_inblock_max,out_channel)

        for i in range(1, self.depth):
            if i%2 == 0:
                out_channel *= 2
                self.layers = utils.add_conv2d_block_left(self.layers, self.n_conv_inblock_max, out_channel)

            else:
                self.layers = utils.add_pool_block(self.layers,self.max_pool_layers)

    def velocity(self, gBest, Cg):
        self.vel = utils.computeVelocity(gBest, self.pBest.layers, self.layers, Cg)

    def update(self):
        """
        Update the particles
        :return: None
        """
        new_p = utils.updateLeftLayer(self.layers, self.vel)
        self.layers = new_p
        self.model = None

    ##### Model methods ####
    def model_compile(self):
        list_layers = self.layers
        self.model = Model()
        inputs = keras.layers.Input((self.input_height, self.input_width, self.input_channels))
        p0 = inputs
        c1 = self.down_conv_block(p0, list_layers[0]["n_filters"],list_layers[0]["n_conv"])
        p1 = self.down_pool_block(c1,list_layers[1]["n_pool"])
        c2 = self.down_conv_block(p1, list_layers[2]["n_filters"], list_layers[2]["n_conv"])
        p2 = self.down_pool_block(c2, list_layers[3]["n_pool"])
        c3 = self.down_conv_block(p2, list_layers[4]["n_filters"], list_layers[4]["n_conv"])
        p3 = self.down_pool_block(c3, list_layers[5]["n_pool"])
        c4 = self.down_conv_block(p3, list_layers[6]["n_filters"], list_layers[6]["n_conv"])
        p4 = self.down_pool_block(c4, list_layers[7]["n_pool"])
        # n_filter_bn = list_layers[6]["n_filters"]*2
        # bn = self.bottleneck(p4, n_filter_bn)

        u1 = self.up_block(p4, c4,list_layers[6]["n_filters"],list_layers[7]["n_pool"],list_layers[6]["n_conv"])
        u2 = self.up_block(u1, c3,list_layers[4]["n_filters"],list_layers[7]["n_pool"],list_layers[4]["n_conv"])
        u3 = self.up_block(u2, c2,list_layers[2]["n_filters"],list_layers[7]["n_pool"],list_layers[2]["n_conv"])
        u4 = self.up_block(u3, c1,list_layers[0]["n_filters"],list_layers[7]["n_pool"],list_layers[0]["n_conv"])

        outputs = keras.layers.Conv2D(1, (1, 1), padding="same", activation="sigmoid")(u4)
        self.model = keras.models.Model(inputs, outputs)

        self.model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["acc"])

        self.model.summary()
    def model_update_compile(self):
        list_layers = self.layers
        self.model = Model()

        inputs = keras.layers.Input((self.input_height, self.input_width, self.input_channels))
        p0 = inputs
        for i in range(8):
            if i == 0:
                c1 = keras.layers.Conv2D(list_layers[0]["list"][0, 1], (3, 3), padding="same", strides=1,activation="relu")(p0)
                for j in range(1,list_layers[i]["list"].shape[0]):
                    c1 = keras.layers.Conv2D(list_layers[0]["list"][j,1], (3,3), padding="same", strides=1, activation="relu")(c1)
            if i == 1:
                p1 = keras.layers.MaxPool2D((2, 2), (2, 2))(c1)
            if i == 2:
                c2 = keras.layers.Conv2D(list_layers[2]["list"][0, 1], (3, 3), padding="same", strides=1,activation="relu")(p1)
                for j in range(1,list_layers[i]["list"].shape[0]):
                    c2 = keras.layers.Conv2D(list_layers[2]["list"][j,1], (3,3), padding="same", strides=1, activation="relu")(c2)
            if i == 3:
                p2 = keras.layers.MaxPool2D((2, 2), (2, 2))(c2)
            if i == 4:
                c3 = keras.layers.Conv2D(list_layers[4]["list"][0, 1], (3, 3), padding="same", strides=1,activation="relu")(p2)
                for j in range(1,list_layers[i]["list"].shape[0]):
                    c3 = keras.layers.Conv2D(list_layers[4]["list"][j,1], (3,3), padding="same", strides=1, activation="relu")(c3)
            if i == 5:
                p3 = keras.layers.MaxPool2D((2, 2), (2, 2))(c3)
            if i == 6:
                c4 = keras.layers.Conv2D(list_layers[6]["list"][0, 1], (3, 3), padding="same", strides=1,activation="relu")(p3)
                for j in range(1,list_layers[i]["list"].shape[0]):
                    c4 = keras.layers.Conv2D(list_layers[6]["list"][j,1], (3,3), padding="same", strides=1, activation="relu")(c4)
            if i == 7:
                p4 = keras.layers.MaxPool2D((2, 2), (2, 2))(c4)
        for i in range(8):
            if i == 0:
                u1 = keras.layers.UpSampling2D((2, 2))(p4)
                concat = keras.layers.Concatenate()([u1, c4])
            if i == 1:
                c6 = keras.layers.Conv2D(list_layers[6]["list"][len(list_layers[6]["list"])-1,1], (3, 3), padding="same", strides=1, activation="relu")(concat)
                for i in range(1, list_layers[6]["list"].shape[0]):
                    c6 = keras.layers.Conv2D(list_layers[6]["list"][len(list_layers[6]["list"])-1-i,1], (3, 3), padding="same", strides=1, activation="relu")(c6)
            if i == 2:
                u2 = keras.layers.UpSampling2D((2, 2))(c6)
                concat = keras.layers.Concatenate()([u2, c3])
            if i == 3:
                c7 = keras.layers.Conv2D(list_layers[4]["list"][len(list_layers[4]["list"])-1,1], (3, 3), padding="same", strides=1, activation="relu")(concat)
                for i in range(1,list_layers[4]["list"].shape[0]):
                    c7 = keras.layers.Conv2D(list_layers[4]["list"][len(list_layers[4]["list"])-1-i,1], (3, 3), padding="same", strides=1, activation="relu")(c7)
            if i == 4:
                u3 = keras.layers.UpSampling2D((2, 2))(c7)
                concat = keras.layers.Concatenate()([u3, c2])
            if i == 5:
                c8 = keras.layers.Conv2D(list_layers[2]["list"][len(list_layers[2]["list"])-1,1], (3, 3), padding="same", strides=1, activation="relu")(concat)
                for i in range(1, list_layers[2]["list"].shape[0]):
                    c8 = keras.layers.Conv2D(list_layers[2]["list"][len(list_layers[2]["list"])-1-i,1], (3, 3), padding="same", strides=1, activation="relu")(c8)
            if i == 6:
                u4 = keras.layers.UpSampling2D((2, 2))(c8)
                concat = keras.layers.Concatenate()([u4, c1])
            if i == 7:
                c9 = keras.layers.Conv2D(list_layers[0]["list"][len(list_layers[0]["list"])-1,1], (3, 3), padding="same", strides=1, activation="relu")(concat)
                for i in range(1,list_layers[0]["list"].shape[0]):
                    c9 = keras.layers.Conv2D(list_layers[0]["list"][len(list_layers[0]["list"])-1-i,1], (3, 3), padding="same", strides=1, activation="relu")(c9)
        outputs = keras.layers.Conv2D(1, (1, 1), padding="same", activation="sigmoid")(c9)
        self.model = keras.models.Model(inputs, outputs)

        self.model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["acc"])

        self.model.summary()

    # def model_fit(self, train_gen, valid_gen, train_steps, valid_steps,epochs):
    #     # TODO: add option to only use a sample size of the dataset
    #
    #     hist = self.model.fit_generator(train_gen=train_gen,validation_data=valid_gen,steps_per_epoch=train_steps,\
    #                                     validation_steps=valid_steps,epochs=epochs)
    #
    #     return hist
    #
    # def model_fit_complete(self,  train_gen, valid_gen, train_steps, valid_steps,epochs):
    #     hist = self.model.fit_generator(train_gen=train_gen, validation_data=valid_gen, steps_per_epoch=train_steps, \
    #                                     validation_steps=valid_steps, epochs=epochs)
    #     return hist
    def model_fit(self, x_train, y_train, batch_size, epochs):
        # TODO: add option to only use a sample size of the dataset

        hist = self.model.fit(x=x_train, y=y_train, validation_split=0.0, batch_size=batch_size, epochs=epochs)

        return hist

    def model_fit_complete(self, x_train, y_train, batch_size, epochs):
        hist = self.model.fit(x=x_train, y=y_train, validation_split=0.0, batch_size=batch_size, epochs=epochs)

        return hist
    def model_delete(self):
        # This is used to free up memory during PSO training
        del self.model
        keras.backend.clear_session()
        tf.reset_default_graph()
        self.model = None

    def down_conv_block(self, x, n_filters,n_conv_inblock):
        c = keras.layers.Conv2D(n_filters, (3, 3), padding="same", strides=1, activation="relu")(x)
        for i in range(1,n_conv_inblock):
            c = keras.layers.Conv2D(n_filters, (3,3), padding="same", strides=1, activation="relu")(c)
        return c
    def down_pool_block(self,x, n_pool):
        p = keras.layers.MaxPool2D((2, 2), (2, 2))(x)
        # for i in range(1,n_pool):
        #     p = keras.layers.MaxPool2D((2, 2), (2, 2))(p)
        return p
    def up_block(self, x, skip, n_filters, n_upconv_inblock, n_conv_inblock):
        #n_upconv_inblock = n_pool
        #n_filters = n_filters which is in an opposite left side
        us = keras.layers.UpSampling2D((2, 2))(x)
        # for i in range(1,n_upconv_inblock):
        #     us = keras.layers.UpSampling2D((2, 2))(us)
        concat = keras.layers.Concatenate()([us, skip])
        c = keras.layers.Conv2D(n_filters, (3, 3), padding="same", strides=1, activation="relu")(concat)
        for i in range(1,n_conv_inblock):
            c = keras.layers.Conv2D(n_filters, (3, 3), padding="same", strides=1, activation="relu")(c)
        return c

    def bottleneck(self,x, n_filters):
        c = keras.layers.Conv2D(n_filters, (3,3), padding="same", strides=1, activation="relu")(x)
        c = keras.layers.Conv2D(n_filters, (3,3), padding="same", strides=1, activation="relu")(c)
        return c