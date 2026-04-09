import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
import numpy as np
import os.path
import sys
sys.path.append('./tools/')
from ops import *


class DCGAN(object):
    def __init__(self, sess, lr, keep_prob, model_num, batch_size=64, decay_steps=None,
                 gan_loss_weight=None, fea_loss_weight=None, age_loss_weight=None,
                 tv_loss_weight=None):

        self.sess = sess
        self.NUM_CLASSES = 2000
        self.KEEP_PROB = keep_prob
        self.train_layers = ['conv1', 'conv2', 'conv3', 'conv4', 'conv5', 'fc6', 'fc7']
        self.skip_layers = ['fc8']
        self.learning_rate = lr
        self.decay_steps = decay_steps
        self.learning_rate_decay_factor = 0.1
        self.model_num = model_num
        self._extra_train_ops = []
        self.batch_size = batch_size
        self.mean = tf.constant([104., 117., 124.])
        self.fea_loss_weight = fea_loss_weight
        self.age_loss_weight = age_loss_weight
        self.gan_loss_weight = gan_loss_weight
        self.tv_loss_weight = tv_loss_weight
        self.weight_decay_rate = 0.0005
        self.loss = 0.033

    def inference(self, x, scope_name='alexnet', reuse=False):
        with tf.variable_scope(scope_name, reuse=reuse) as scope:
            conv1 = conv(x, 11, 11, 96, 4, 4, padding='VALID', name='conv1')
            pool1 = max_pool(conv1, 3, 3, 2, 2, padding='VALID', name='pool1')
            norm1 = lrn(pool1, 2, 2e-05, 0.75, name='norm1')

            conv2 = conv(norm1, 5, 5, 256, 1, 1, groups=2, name='conv2')
            pool2 = max_pool(conv2, 3, 3, 2, 2, padding='VALID', name='pool2')
            norm2 = lrn(pool2, 2, 2e-05, 0.75, name='norm2')

            conv3 = conv(norm2, 3, 3, 384, 1, 1, name='conv3')
            conv4 = conv(conv3, 3, 3, 384, 1, 1, groups=2, name='conv4')
            conv5 = conv(conv4, 3, 3, 256, 1, 1, groups=2, name='conv5')
            pool5 = max_pool(conv5, 3, 3, 2, 2, padding='VALID', name='pool5')

            flattened = tf.reshape(pool5, [-1, 6 * 6 * 256])
            fc6 = fc(flattened, 6 * 6 * 256, 4096, name='fc6')
            dropout6 = dropout(fc6, self.KEEP_PROB)

            fc7 = fc(dropout6, 4096, 4096, name='fc7')
            dropout7 = dropout(fc7, self.KEEP_PROB)
            self.fc8 = fc(dropout7, 4096, self.NUM_CLASSES, relu=False, name='fc8')

            return scope

    def face_dcgan_alexnet(self, x, scope_name='alexnet', if_age=False, reuse=False):
        with tf.variable_scope(scope_name, reuse=reuse) as scope:
            conv1 = conv(x, 11, 11, 96, 4, 4, padding='VALID', name='conv1')
            pool1 = max_pool(conv1, 3, 3, 2, 2, padding='VALID', name='pool1')
            norm1 = lrn(pool1, 2, 2e-05, 0.75, name='norm1')

            conv2 = conv(norm1, 5, 5, 256, 1, 1, groups=2, name='conv2')
            pool2 = max_pool(conv2, 3, 3, 2, 2, padding='VALID', name='pool2')
            norm2 = lrn(pool2, 2, 2e-05, 0.75, name='norm2')

            conv3 = conv(norm2, 3, 3, 384, 1, 1, name='conv3')
            self.conv3 = conv3
            conv4 = conv(conv3, 3, 3, 384, 1, 1, groups=2, name='conv4')
            self.conv4 = conv4
            conv5 = conv(conv4, 3, 3, 256, 1, 1, groups=2, name='conv5')
            self.conv5 = conv5
            pool5 = max_pool(conv5, 3, 3, 2, 2, padding='VALID', name='pool5')
            self.pool5 = pool5

            flattened = tf.reshape(pool5, [-1, 6 * 6 * 256])
            fc6 = fc(flattened, 6 * 6 * 256, 4096, name='fc6')
            self.fc6 = fc6
            dropout6 = dropout(fc6, self.KEEP_PROB)

            fc7 = fc(dropout6, 4096, 4096, name='fc7')
            self.fc7 = fc7
            dropout7 = dropout(fc7, self.KEEP_PROB)

            face_fc9 = fc(dropout7, 4096, 256, name='new_1')
            self.fc9 = face_fc9
            self.face_logits = fc(face_fc9, 256, self.NUM_CLASSES, relu=False, name='new_2')

            if if_age:
                age_fc6 = fc(flattened, 6 * 6 * 256, 4096, name='age_fc6')
                age_dropout6 = dropout(age_fc6, self.KEEP_PROB)
                age_fc7 = fc(age_dropout6, 4096, 4096, name='age_fc7')
                age_dropout7 = dropout(age_fc7, self.KEEP_PROB)
                self.age_logits = fc(age_dropout7, 4096, 5, name='age_fc8', relu=False)

            return scope

    # alias used in train_dcgan_lsgan_transfer
    def face_age_alexnet(self, x, if_age=False, reuse=False):
        return self.face_dcgan_alexnet(x, scope_name='alexnet', if_age=if_age, reuse=reuse)

    def ResnetGenerator(self, image, name, n_blocks=6, condition=None, mode='train', reuse=False):
        with tf.variable_scope(name):
            if reuse:
                tf.get_variable_scope().reuse_variables()

            if condition is not None:
                image = tf.concat([image, condition], axis=3)

            x = tf.nn.relu(self.batch_norm('bn1', conv2d(image, 32, 7, 7, d_h=1, d_w=1, name='conv1'), mode=mode))
            x = tf.nn.relu(self.batch_norm('bn2', conv2d(x, 64, 3, 3, name='conv2'), mode=mode))
            x = tf.nn.relu(self.batch_norm('bn3', conv2d(x, 128, 3, 3, name='conv3'), mode=mode))

            for i in range(n_blocks):
                with tf.variable_scope('unit_%d' % i):
                    x = self.residual(x, 3, 128)

            x_shape = x.get_shape().as_list()
            x = deconv2d(x, [x_shape[0], x_shape[1] * 2, x_shape[1] * 2, 64], 3, 3, name="deconv1")
            x = tf.nn.relu(self.batch_norm('bn4', x, mode=mode))

            x_shape = x.get_shape().as_list()
            x = deconv2d(x, [x_shape[0], x_shape[1] * 2, x_shape[1] * 2, 32], 3, 3, name="deconv2")
            x = tf.nn.relu(self.batch_norm('bn5', x, mode=mode))

            x = conv2d(x, 3, 7, 7, d_h=1, d_w=1, name='conv4')

            return tf.nn.tanh(x)

    def PatchDiscriminator(self, image, name, condition=None, mode='train', reuse=False):
        with tf.variable_scope(name):
            if reuse:
                tf.get_variable_scope().reuse_variables()

            x = lrelu(conv2d(image, 64, 4, 4, name='dis'))
            if condition is not None:
                x = tf.concat([x, condition], axis=3)

            x = lrelu(self.batch_norm('dis_bn0', conv2d(x, 128, 4, 4, name='dis_1'), mode=mode))
            x = lrelu(self.batch_norm('dis_bn1', conv2d(x, 256, 4, 4, name='dis_2'), mode=mode))
            x = lrelu(self.batch_norm('dis_bn2', conv2d(x, 512, 4, 4, d_h=1, d_w=1, name='dis_3'), mode=mode))
            x = conv2d(x, 512, 4, 4, d_h=1, d_w=1, name='dis_4')

            return x

    def generate_images(self, source_img_128, true_label_fea, stable_bn=False, reuse=False, mode='test'):
        g_source = self.ResnetGenerator(source_img_128, name='generator', condition=true_label_fea,
                                        mode=mode, reuse=reuse)
        if stable_bn:
            train_ops = self._extra_train_ops
            self.optim = tf.group(*train_ops)
        return g_source

    def residual(self, x, filter_width, out_channels, mode='train'):
        in_channels = x.get_shape().as_list()[-1]
        orig_x = x

        with tf.variable_scope('sub1'):
            x = conv2d(x, out_channels, filter_width, filter_width, d_h=1, d_w=1, name='conv1')
            x = self.batch_norm('bn1', x, mode=mode)
            x = tf.nn.relu(x)

        with tf.variable_scope('sub2'):
            x = conv2d(x, out_channels, filter_width, filter_width, d_h=1, d_w=1, name='conv2')
            x = self.batch_norm('bn2', x, mode=mode)

        with tf.variable_scope('sub_add'):
            if in_channels != out_channels:
                orig_x = tf.pad(orig_x, [[0, 0], [0, 0],
                                          [(out_channels - in_channels) // 2,
                                           (out_channels - in_channels) // 2]])
            x += orig_x

        return x

    def batch_norm(self, name, x, mode='train'):
        with tf.variable_scope(name):
            params_shape = [x.get_shape()[-1]]

            beta = tf.get_variable('beta', params_shape, tf.float32,
                                   initializer=tf.constant_initializer(0.0, tf.float32))
            gamma = tf.get_variable('gamma', params_shape, tf.float32,
                                    initializer=tf.constant_initializer(1.0, tf.float32))

            if mode == 'train':
                mean, variance = tf.nn.moments(x, [0, 1, 2], name='moments')
                moving_mean = tf.get_variable('moving_mean', params_shape, tf.float32,
                                              initializer=tf.constant_initializer(0.0, tf.float32),
                                              trainable=False)
                moving_variance = tf.get_variable('moving_variance', params_shape, tf.float32,
                                                  initializer=tf.constant_initializer(1.0, tf.float32),
                                                  trainable=False)
                self._extra_train_ops.append(
                    tf.assign(moving_mean, moving_mean * 0.9 + mean * 0.1))
                self._extra_train_ops.append(
                    tf.assign(moving_variance, moving_variance * 0.9 + variance * 0.1))
            else:
                mean = tf.get_variable('moving_mean', params_shape, tf.float32,
                                       initializer=tf.constant_initializer(0.0, tf.float32),
                                       trainable=False)
                variance = tf.get_variable('moving_variance', params_shape, tf.float32,
                                           initializer=tf.constant_initializer(1.0, tf.float32),
                                           trainable=False)

            y = tf.nn.batch_normalization(x, mean, variance, beta, gamma, 0.001)
            y.set_shape(x.get_shape())
            return y

    def decay(self):
        costs = []
        for var in tf.trainable_variables():
            if var.op.name.find(r'weights') > 0:
                costs.append(tf.nn.l2_loss(var))
        return tf.multiply(self.weight_decay_rate, tf.add_n(costs))

    def get_vars(self):
        t_vars = tf.global_variables()

        alexnet_vars = [var for var in t_vars if 'alexnet' in var.name]
        self.alexnet_vars = [var for var in alexnet_vars if 'age' not in var.name]
        self.age_vars = [var for var in t_vars if 'age' in var.name]

        self.save_d_vars = [var for var in t_vars if 'discriminator' in var.name]
        self.save_g_vars = [var for var in t_vars if 'generator' in var.name]
        for var in self.save_g_vars:
            print(var.name)

        t_vars = tf.trainable_variables()
        self.d_vars = [var for var in t_vars if 'discriminator' in var.name]
        self.g_vars = [var for var in t_vars if 'generator' in var.name]

    def save(self, checkpoint_dir, step, prefix):
        model_name = prefix + '.model'
        if not os.path.exists(checkpoint_dir):
            os.makedirs(checkpoint_dir)
        self.saver.save(self.sess, os.path.join(checkpoint_dir, model_name), global_step=step)

    def load(self, saver, prefix=None, model_num=None):
        print(" [*] Reading checkpoints...")
        saver.restore(self.sess, 'model/dcgan/dcgan.model-399999')
        return True

    def load_model(self, model_name):
        print("load model " + model_name)
        self.saver.restore(self.sess, model_name)
