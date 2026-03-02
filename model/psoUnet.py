import numpy as np
from copy import deepcopy
import keras
import keras.backend
from keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from model.population import Population
from model.data_generator import get_data


class psoUnet:
    def __init__(self,
                 dataset: str,
                 n_iter: int,
                 pop_size: int,
                 batch_size: int,
                 epochs: int,
                 n_left_layer: int,
                 n_conv_inblock_max: int,
                 max_pool_layers: int,
                 n_filter_max: int,
                 input_width: int,
                 input_height: int,
                 input_channels=1
                 ):
        """

        :param dataset: name of dataset
        :param n_iter:
        :param pop_size: number of particles in population
        :param batch_size: number of input batch size
        :param epochs: number of
        :param n_left_layer:
        :param n_conv_inblock_max:
        :param max_pool_layers:
        :param n_filter_max:
        :param input_width: input width size
        :param input_height: input height size
        :param input_channels: input channel size (default = 1)
        """
        self.pop_size = pop_size
        self.n_iter = n_iter
        self.epochs = epochs

        self.batch_size = batch_size
        self.gBest_acc = np.zeros(n_iter)
        self.gBest_test_acc = np.zeros(n_iter)
        # define call back
        callbacks = [
            EarlyStopping(patience=10, verbose=1),
            ReduceLROnPlateau(factor=0.1, patience=3, min_lr=0.00001, verbose=1),
            ModelCheckpoint('model-tgs-salt.h5', verbose=1, save_best_only=True, save_weights_only=True)
        ]
        if dataset == "flood":
            self.path_train = './dataset/TrainingDataset/'
        X, y = get_data(self.path_train, input_height, input_height, input_channels, train=True)
        self.x_train, self.x_test, self.y_train, self.y_test = train_test_split(X, y, test_size=0.15, random_state=2018)

        print("Initializing population...")
        self.population = Population(pop_size, n_left_layer, \
                                     n_conv_inblock_max, max_pool_layers, input_width, input_height, input_channels,
                                     n_filter_max)

        print("Verifying accuracy of the current gBest...")
        print(self.population.particle[0])
        self.gBest = deepcopy(self.population.particle[0])
        self.gBest.model_compile()
        hist = self.gBest.model_fit(self.x_train, self.y_train, batch_size=batch_size, epochs=epochs)
        test_metrics = self.gBest.model.evaluate(x=self.x_test, y=self.y_test, batch_size=batch_size)
        self.gBest.model_delete()

        self.gBest_acc[0] = hist.history['acc'][-1]
        self.gBest_test_acc[0] = test_metrics[1]

        self.population.particle[0].acc = hist.history['acc'][-1]
        self.population.particle[0].pBest.acc = hist.history['acc'][-1]

        print("Current gBest acc: " + str(self.gBest_acc[0]) + "\n")
        print("Current gBest test acc: " + str(self.gBest_test_acc[0]) + "\n")

        print("Looking for a new gBest in the population...")
        for i in range(1, self.pop_size):
            print('Initialization - Particle: ' + str(i + 1))
            print(self.population.particle[i])

            self.population.particle[i].model_compile()
            hist = self.population.particle[i].model_fit(self.x_train, self.y_train, batch_size=batch_size,
                                                         epochs=epochs)

            self.population.particle[i].acc = hist.history['acc'][-1]
            self.population.particle[i].pBest.acc = hist.history['acc'][-1]

            if self.population.particle[i].pBest.acc >= self.gBest_acc[0]:
                print("Found a new gBest.")
                self.gBest = deepcopy(self.population.particle[i])
                self.gBest_acc[0] = self.population.particle[i].pBest.acc
                print("New gBest acc: " + str(self.gBest_acc[0]))

                test_metrics = self.gBest.model.evaluate(x=self.x_test, y=self.y_test, batch_size=batch_size)
                self.gBest_test_acc[0] = test_metrics[1]
                print("New gBest test acc: " + str(self.gBest_acc[0]))

            self.population.particle[i].model_delete()
            self.gBest.model_delete()

    def fit(self, Cg):
        for i in range(1, self.n_iter):
            gBest_acc = self.gBest_acc[i - 1]
            gBest_test_acc = self.gBest_test_acc[i - 1]

            for j in range(self.pop_size):
                print('Iteration: ' + str(i) + ' - Particle: ' + str(j + 1))

                # Update particle velocity
                self.population.particle[j].velocity(self.gBest.layers, Cg)

                # Update particle architecture
                self.population.particle[j].update()

                print('Particle NEW architecture: ')
                print(self.population.particle[j])

                # Compute the acc in the updated particle
                self.population.particle[j].model_update_compile()
                hist = self.population.particle[j].model_fit(self.x_train, self.y_train, batch_size=self.batch_size,
                                                             epochs=self.epochs)
                self.population.particle[j].model_delete()

                self.population.particle[j].acc = hist.history['acc'][-1]

                f_test = self.population.particle[j].acc
                pBest_acc = self.population.particle[j].pBest.acc

                if f_test >= pBest_acc:
                    print("Found a new pBest.")
                    print("Current acc: " + str(f_test))
                    print("Past pBest acc: " + str(pBest_acc))
                    pBest_acc = f_test
                    self.population.particle[j].pBest = deepcopy(self.population.particle[j])

                    if pBest_acc >= gBest_acc:
                        print("Found a new gBest.")
                        gBest_acc = pBest_acc
                        self.gBest = deepcopy(self.population.particle[j])
                        self.gBest.model_update_compile()
                        hist = self.gBest.model_fit(self.x_train, self.y_train, batch_size=self.batch_size,
                                                    epochs=self.epochs)
                        test_metrics = self.gBest.model.evaluate(x=self.x_test, y=self.y_test,
                                                                 batch_size=self.batch_size)
                        self.gBest.model_delete()
                        gBest_test_acc = test_metrics[1]

            self.gBest_acc[i] = gBest_acc
            self.gBest_test_acc[i] = gBest_test_acc

            print("Current gBest acc: " + str(self.gBest_acc[i]))
            print("Current gBest test acc: " + str(self.gBest_test_acc[i]))

    def fit_gBest(self, batch_size, epochs):
        print("\nFurther training gBest model...")
        self.gBest.model_update_compile()
        trainable_count = int(np.sum([keras.backend.count_params(p) for p in set(self.gBest.model.trainable_weights)]))
        print("gBest's number of trainable parameters: " + str(trainable_count))
        self.gBest.model_fit_complete(self.x_train, self.y_train, batch_size=batch_size, epochs=epochs)

        return trainable_count

    def evaluate_gBest(self, batch_size):
        print("\nEvaluating gBest model on the test set...")

        metrics = self.gBest.model.evaluate(x=self.x_test, y=self.y_test, batch_size=batch_size)

        print("\ngBest model loss in the test set: " + str(metrics[0]) + " - Test set accuracy: " + str(metrics[1]))
        return metrics
