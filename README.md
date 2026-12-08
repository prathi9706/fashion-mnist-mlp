# Fashion-MNIST Classifier

A multilayer feed-forward network (784-128-64-10) in TensorFlow/Keras. Test accuracy about 87%.

    pip install -r requirements.txt
    python fashion_mnist_mlp.py

Main limitation: similar garments such as shirts and coats are confused, because dense layers ignore image structure.
