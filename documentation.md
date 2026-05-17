first file data.py 

get_loaders is basically the function to organize the data prep code so we dont have to call it several times 
MNIST is a dataset of 70 , 000 handwritten digit images , and each image is a grid of 28*28 pixels and each pixel stores a number between 0 to 255. but pytoech needs them as tensors with values 0 to 1 , so TOTensor() does that for us when the data loads.
train_data and test_data is simple loading the trainsing part of the data and the testing part of the data.

A gpu or cpu can't handle all 60, 000 images at once so the Dataloader wraps the dataset and serves it in batches with in this case the batch_size is 64 and shuffle = true so that the training loop , the model doesn't memorize the patterns.


# in model.py 

we are basically getting the CNN from nn library inhering its basic properties and giving a few of ours.

self_conv1 , is basically there is 1 input channel as in number of variables on the image and 16 filters and kernel size =3 that is the filters are 3*3 and they slide across the image 16 times and  produce 16 feature maps. After this the data goes from shape ( 64 , 1 , 28 , 28 ) to ( 64 , 16 , 26 , 26) shrinks to 26 cause 3*3 filter can't go right to the edge.

the self_conv2 , second conovolution layer , as 16 channels coming the 16 feature maps from conv1. This layers learn 32 filter on top of those same kernel size so its detecting patterns already found in conv1.

self.pool is there to shrink the feature maps by taking the maximum value in each 2*2 block making the feautre map 13*13. it reduces computation and it makes the network less sensitive.