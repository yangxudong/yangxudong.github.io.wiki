Welcome to the yangxudong.github.io wiki!

# Tensorflow
## 孪生网络
```
output1 = siamese_nn(address1, num_features)
# Declare that we will use the same variables on the second string
with tf.variable_scope(tf.get_variable_scope(), reuse=True):
    output2 = siamese_nn(address2, num_features)
```

[测试新页面](y_page)