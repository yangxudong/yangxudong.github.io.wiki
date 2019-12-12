Welcome to the 杨旭东 wiki!

[自然语言处理](自然语言处理)

# 机器学习
## 距离
convert the cosine similarity into an angular distance

![f1]

## 脏数据清洗
[An Empirical Study of Example Forgetting during Deep Neural Network Learning](https://arxiv.org/abs/1812.05159) - [github](https://github.com/mtoneva/example_forgetting)
[Confidence Learning](https://l7.curtisnorthcutt.com/confident-learning)


# Tensorflow
## 孪生网络
```
output1 = siamese_nn(address1, num_features)
# Declare that we will use the same variables on the second string
with tf.variable_scope(tf.get_variable_scope(), reuse=True):
    output2 = siamese_nn(address2, num_features)
```
## 写tfrecord文件
遇到一个读tfrecord文件出错的问题：
```
DataLossError (see above for traceback): corrupted record at 0
```
排查原因是因为在写写tfrecord时用错了API，应该用`writer = tf.python_io.TFRecordWriter(output_file)`，而我用成了`writer = tf.gfile.GFile(output_file, 'w')`。tfrecord文件的每条记录都有一些crc校验信息，而用gfile写入时不会写入这些校验信息，导致读取失败。
```
    writer = tf.python_io.TFRecordWriter(output_file)
    count = 0
    for record in result:
        item_id = record["item_id"]
        label = record["label"]
        weight = record["weight"]
        input_ids = record["input_ids"]
        input_mask = record["input_mask"]
        input_types = record["input_types"]
        logits = record["logits"]
        probs = record["probs_float"]
        features = collections.OrderedDict()
        features["title_input_ids"] = create_int_feature(input_ids)
        features["title_input_mask"] = create_int_feature(input_mask)
        features["title_input_types"] = create_int_feature(input_types)
        features["item_id"] = create_int_feature([item_id])
        # features["embedding"] = create_float_feature(embedding)
        features["logits"] = create_float_feature(logits)
        features["probs"] = create_float_feature(probs)
        features["label"] = create_int_feature([label])
        features["weight"] = create_float_feature([weight])
        tf_example = tf.train.Example(features=tf.train.Features(feature=features))
        writer.write(tf_example.SerializeToString())
```

[f1]: http://chart.apis.google.com/chart?cht=tx&chl=sim(u,v)=\left(1-arccos\left(\frac{u{\cdot}v}{{||u||}{||v||}}\right)/\pi\right)


