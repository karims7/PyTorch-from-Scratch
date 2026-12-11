import gzip
import os
import flame
from flame.utils.data import Dataset
import numpy as np

class MNIST(Dataset):

    urls = ['https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz',
            'https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz',
            'https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz',
            'https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz',]
    name = 'mnist-data-py'
    dirname = 'mnist'

    def __init__(self, path_data, path_label, transform=None, target_transform=None):
        self.data = self._load_mnist(path_data, header_size=16).reshape((-1, 28, 28))
        self.labels = self._load_mnist(path_label, header_size=8)
        self.transform = transform
        self.target_transform = target_transform

    def _load_mnist(self, path, header_size):
        with gzip.open(path, 'rb') as f:
            data = np.frombuffer(f.read(), np.uint8, offset=header_size)
        return np.asarray(data, dtype=np.uint8)

    @classmethod
    def splits(cls, root='.data', train_data='train-images-idx3-ubyte.gz', train_label='train-labels-idx1-ubyte.gz',
               test_data='t10k-images-idx3-ubyte.gz', test_label='t10k-labels-idx1-ubyte.gz', **kwargs):
        path = os.path.join(root, cls.dirname, cls.name)
        if not os.path.isdir(path):
            path = cls.download(root)
        train_data = os.path.join(path, train_data)
        train_label = os.path.join(path, train_label)
        test_data = os.path.join(path, test_data)
        test_label = os.path.join(path, test_label)
        return MNIST(train_data, train_label, **kwargs), MNIST(test_data, test_label, **kwargs)

    def __getitem__(self, item):
        data = self.data[item].tolist()
        label = self.labels[item].tolist()

        if self.transform is not None:
            data = self.transform(data)

        if self.target_transform is not None:
            label = self.target_transform(label)

        return data, label

    def __setitem__(self, key, value):
        self.data[key], self.labels[key] = value

    def __len__(self):
        return len(self.data)
