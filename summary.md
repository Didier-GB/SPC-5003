# Summary of results

## Linear regression

| measure | value |
|---|---|
| final training cost | 18.93 |
| final validation cost | 22.49 |
| test cost | 25.08 | 
| test mean absolute error | 5.78 drinks |

The learned rule was `drinks = 40.27 + 3.08 * temperature - 16.10 * price`. The rule used to make the data was `40 + 3 * temperature - 15 * price`, so the model recovered it closely.

**Suitability:** the target is a number and depends on the features in a straight line, so linear regression fits this well.

**Convergence:** the cost drops quickly and is flat well before 200 iterations.

**Limitations:** the error cannot go to zero because random noise was added. The test cost is a bit higher than the training cost. Real sales probably do not follow a straight line at all temperatures and prices.

## Logistic regression

| measure | value |
|---|---|
| final training cost | 0.380 |
| final validation cost | 0.450 |
| test accuracy | 0.875 |
| precision | 0.881 |
| recall | 0.867 |
| F1 score | 0.874 |

On the test set there were 7 false positives and 8 false negatives out of 120.

**Suitability:** there are two classes and the true boundary is a straight line, so logistic regression is a good choice.

**Convergence:** both curves flatten within about 200 iterations. The validation cost is slightly higher than the training cost.

**Limitations:** the labels were drawn from a probability, so deliveries near the boundary can go either way. Some mistakes cannot be avoided.

## Multi-layer perceptron

| hidden neurons | training cost | validation cost |
|---|---|---|
| 2 | 0.663 | 0.660 |
| 8 | 0.388 | 0.458 |
| 32 | 0.052 | 0.136 |

I chose 32 hidden neurons because it had the lowest validation cost. On the test set it got accuracy 0.900, precision 0.880, recall 0.880 and F1 0.880.

**Suitability:** the scoring region is a ring, which a straight line cannot separate. The hidden layer lets the model make a curved boundary.

**Convergence:** the cost falls steeply and then flattens. Late in training the validation cost rises slightly while the training cost still falls, which shows some overfitting.

**Limitations:** most of the gap between training and test results is near the edges of the ring, where noise was added. Possible improvements are stopping earlier or using more training data.

## Convolutional neural network

Fill in these values after running `cnn.ipynb`.

| measure | value |
|---|---|
| number of parameters | 217 |
| final training cost | 0.001 |
| final validation cost | 0.003 |
| test accuracy | 1.000 |
| precision | 1.000 |
| recall | 1.000 |
| F1 score | 1.000 |

**Suitability:** the shape can be anywhere in the image. A CNN uses the same filters at every position, and global max pooling only keeps whether a shape was found.

**Convergence:** both costs start at about 0.65, fall greatly over the first 10 epochs and are almost flat from about epoch 20, ending at 0.001 for training and 0.003 for validation. The two curves stay very close, so the model has converged with no clear sign of overfitting. Fewer than 60 epochs would have been enough.

**Limitations:** the images are very simple, with one shape of a fixed size and the same way up. The model would probably struggle with rotated or larger shapes.
