'''
model :   a classification model that uses transfer learning to classify images into 2 classes. 
dataset:  https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

aim is to detect pneumonia from chest x-ray images.

tranfer learning model : denseNet121

'''

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D,Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau,ModelCheckpoint
from tensorflow.keras.optimizers import Adam    

from matplotlib import pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import os 
# data augmentation
IMG_SIZE = (224, 224)
BATCH_SIZE = 16

train_datagen = ImageDataGenerator(
    rescale=1./255,
    horizontal_flip=True,
    rotation_range=10,
    brightness_range=[0.8,1.2],
    validation_split=0.2
)
test_datagen = ImageDataGenerator(rescale=1./255)

data_dir = os.path.join(os.getcwd(), 'chest_xray', 'chest_xray')

data_train = train_datagen.flow_from_directory(
    os.path.join(data_dir, 'train'),
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='training',
    shuffle=True
)

data_val = train_datagen.flow_from_directory(
    os.path.join(data_dir, 'train'),
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='validation',
    shuffle=False
)

data_test = test_datagen.flow_from_directory(
    os.path.join(data_dir, 'test'),
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=False
)
# understand the data
def test_run():
    class_names = data_train.class_indices
    print("Class names:", class_names)

    images, labels = next(data_train)
    print("Batch of images shape:", images.shape)
    print("Batch of labels shape:", labels.shape)

    plt.figure(figsize=(10, 4))
    for i in range(4):
        ax = plt.subplot(1, 4, i + 1)
        plt.imshow(images[i])
        ax.set_title(f"Label: {labels[i]}")
        plt.axis("off")
    plt.tight_layout()
    plt.show()
'''
You can call test_run() to verify that the data is being loaded correctly and to visualize a few samples from the training set
Just uncomment the next  code.
'''
# test_run()

# fine tuning
base_model = DenseNet121(weights='imagenet', include_top=False, input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
base_model.trainable = False
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.5)(x)
predictions = Dense(1, activation='sigmoid')(x)
model = Model(inputs=base_model.input, outputs=predictions)
if __name__ == "__main__":
    # compile model
    model.compile(optimizer=Adam(learning_rate=0.001), loss='binary_crossentropy', metrics=['accuracy'])

    # callbacks
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=1e-6),
        ModelCheckpoint('best_model.keras', monitor='val_accuracy', save_best_only=True, mode='max')
    ]

    # train
    model.fit(data_train, epochs=10, validation_data=data_val, callbacks=callbacks,verbose=1)

