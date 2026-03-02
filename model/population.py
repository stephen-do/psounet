from model.particle import Particle


class Population:
    def __init__(self,
                 pop_size: int,
                 n_left_layer: int,
                 n_conv_inblock_max: int,
                 max_pool_layers: int,
                 input_width: int,
                 input_height: int,
                 input_channels: int,
                 n_filter_max: int):
        """
        :param pop_size: population size (number of particles)
        :param n_left_layer:
        :param n_conv_inblock_max:
        :param max_pool_layers:
        :param input_width:
        :param input_height:
        :param input_channels:
        :param n_filter_max:
        """

        self.particle = []
        for i in range(pop_size):
            self.particle.append(Particle(n_left_layer,n_conv_inblock_max,max_pool_layers, input_width, input_height, input_channels, n_filter_max))
# if __name__ == '__main__':

#     pop_size = 3
#     n_iter = 5
#     Cg = 0.5
#     print("Initializing population...")
#     population = Population(pop_size,8, 5, 3, 128, 128, 1,32)
#
#     print("Verifying accuracy of the current gBest...")
#     print(population.particle[0])
#     gBest = deepcopy(population.particle[0])
#     print(population.particle[0].layers)
#
#     # print("Looking for a new gBest in the population...")
#     for i in range(1, pop_size):
#         print('Initialization - Particle: ' + str(i + 1))
#         print(population.particle[i])
#     for i in range(0, pop_size):
#         print(population.particle[i].layers)
#     a = utils.differenceLeftLayer(population.particle[0].layers, population.particle[2].layers)
#     b = utils.differenceLeftLayer(population.particle[1].layers, population.particle[2].layers)
#
#     print(a)
#     print(b)
#     v = utils.computeVelocity(population.particle[0].layers,population.particle[1].layers,population.particle[2].layers,Cg)
#     print(v)
#     u = utils.updateLeftLayer(population.particle[2].layers,v)
#     print(u)
#
#     # for i in range(1, n_iter):
#     #
#     #     for j in range(pop_size):
#     #         print('Iteration: ' + str(i) + ' - Particle: ' + str(j + 1))
#     #
#     #                 # Update particle velocity
#     #         population.particle[j].velocity(gBest.layers, Cg)
#     #
#     #                 # Update particle architecture
#     #         population.particle[j].update()
#     #
#     #         print('Particle NEW architecture: ')
#     #         print(population.particle[j])


