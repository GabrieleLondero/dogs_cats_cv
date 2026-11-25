import keras
import numpy as np

model = keras.models.load_model("models/cats_vs_dogs.keras")

image_path = "data/raw/cats_and_dogs_filtered/validation/cats/cat.2032.jpg"

img = keras.utils.load_img(
    image_path,
    target_size=(180, 180)
)

img_array = keras.utils.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)

prediction = model.predict(img_array)[0][0]

if prediction >= 0.5:
    print(f"Dog: {prediction:.2%}")
else:
    print(f"Cat: {1 - prediction:.2%}")
