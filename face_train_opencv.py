import os
import cv2 as cv
import numpy as np

people = [
    'Manjil',
    'Nirdesh'
]
#Or we can do:
# p=[]
# for i in os.listdir(r'/home/manjil-poudel/Documents/PyCharmMiscProject/Faces/train'):
#     p.append(i)
# print(p)

haar_cascade = cv.CascadeClassifier('face_detect.xml')

dir = r'/home/manjil-poudel/Pictures'

features = []
labels = []

def create_train():
    for person in people:
        join = person+'_train'
        path = os.path.join(dir, join)
        label = people.index(person)

        for img in os.listdir(path):
            img_path = os.path.join(path, img)

            img_array = cv.imread(img_path)
            if img_array is None:
                continue
            gray = cv.cvtColor(img_array, cv.COLOR_BGR2GRAY)
            gray = cv.equalizeHist(gray)

            faces_rect = haar_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4)

            for (x,y,w,h) in faces_rect:
                faces_roi = gray[y:y+h, x:x+w]
                face_roi = cv.resize(faces_roi, (200, 200))
                face_roi = np.array(face_roi, dtype=np.uint8)
                features.append(face_roi)
                labels.append(label)

create_train()
print('Training done--------------')

print(f'Length of the features = {len(features)}')
print(f'Length of the labels = {len(labels)}')

labels = np.array(labels, dtype=np.int32)

face_recognizer = cv.face.LBPHFaceRecognizer_create(
    radius=1,
    neighbors=8,
    grid_x=8,
    grid_y=8
)


#Train the Recognizer on the features list and the labels list
face_recognizer.train(features, labels)

face_recognizer.save('face_trained.yml')

np.save('features.npy', features)
np.save('labels.npy', labels)

print('Done')