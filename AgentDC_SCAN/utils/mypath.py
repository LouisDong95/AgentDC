"""
Authors: Wouter Van Gansbeke, Simon Vandenhende
Licensed under the CC BY-NC 4.0 license (https://creativecommons.org/licenses/by-nc/4.0/)
"""
import os


class MyPath(object):
    @staticmethod
    def db_root_dir(database=''):
        db_names = {'cifar-10', 'stl-10', 'cifar-20', 'imagenet', 'imagenet_10', 'imagenet_50', 'imagenet_100', 'imagenet_200', 'imagenet_dogs'}
        assert(database in db_names)

        if database == 'cifar-10':
            return '../../Datasets/Images'

        elif database == 'cifar-20':
            return '../../Datasets/Images'

        elif database == 'stl-10':
            return '../../Datasets/Images'

        elif database in ['imagenet', 'imagenet_10', 'imagenet_50', 'imagenet_100', 'imagenet_200', 'imagenet_dogs']:
            return '../../Datasets/Images'
        
        else:
            raise NotImplementedError
