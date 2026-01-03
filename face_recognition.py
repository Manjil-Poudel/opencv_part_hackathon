import cv2 as cv

haar_cascade = cv.CascadeClassifier('face_detect.xml')

people = ['Manjil','Nirdesh']

face_recognizer = cv.face.LBPHFaceRecognizer_create()
face_recognizer.read('face_trained.yml')

vid = cv.VideoCapture(0)
THRESHOLD=80
while True:
    ret, img = vid.read()
    if not ret:
        break

    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    gray = cv.equalizeHist(gray)

    faces_rect = haar_cascade.detectMultiScale(gray, 1.1, 6)

    for (x, y, w, h) in faces_rect:
        faces_roi = gray[y:y + h, x:x + w]
        face_roi = cv.equalizeHist(faces_roi)

        label, confidence = face_recognizer.predict(face_roi)

        if confidence < THRESHOLD:
            name = people[label]
            text = f"{name} ({confidence:.1f})"
            color = (0, 255, 0)
        else:
            name = "Unknown"
            text = name
            color = (0, 0, 255)

        print(text)

        cv.putText(img, text, (x + 10, y + h + 25),
                   cv.FONT_HERSHEY_COMPLEX, 0.9, color, 2)
        cv.rectangle(img, (x, y), (x + w, y + h), color, 2)

    cv.imshow('Detected Face', img)

    if cv.waitKey(1) & 0xFF == ord('q'):
        break

vid.release()
cv.destroyAllWindows()






