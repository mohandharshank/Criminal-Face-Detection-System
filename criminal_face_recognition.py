import streamlit as st
import cv2
import face_recognition
import os
import numpy as np
import json

def load_criminal_database():
    """Loads criminal images and details from the database."""
    known_faces = []
    known_names = []
    criminal_details = {}
    
    database_path = "criminals/"
    if not os.path.exists(database_path):
        os.makedirs(database_path)
    
    for folder in os.listdir(database_path):
        folder_path = os.path.join(database_path, folder)
        if os.path.isdir(folder_path):
            details_file = os.path.join(folder_path, "details.json")
            image_path = os.path.join(folder_path, "image.jpg")
            
            if os.path.exists(details_file) and os.path.exists(image_path):
                with open(details_file, "r") as f:
                    details = json.load(f)
                    
                image = face_recognition.load_image_file(image_path)
                encoding = face_recognition.face_encodings(image)
                if encoding:
                    known_faces.append(encoding[0])
                    known_names.append(details["name"])
                    criminal_details[details["name"]] = details
    
    return known_faces, known_names, criminal_details

def detect_criminal(frame, known_faces, known_names, criminal_details):
    """Detects criminals in a given frame."""
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    face_locations = face_recognition.face_locations(rgb_frame)
    face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
    
    for face_encoding, face_location in zip(face_encodings, face_locations):
        matches = face_recognition.compare_faces(known_faces, face_encoding, tolerance=0.5)
        name = "Unknown"
        details = None

        if True in matches:
            first_match_index = matches.index(True)
            name = known_names[first_match_index]
            details = criminal_details[name]
            
        top, right, bottom, left = face_location
        color = (0, 0, 255) if name != "Unknown" else (0, 255, 0)
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        cv2.putText(frame, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        
        if details:
            st.write(f"**Identified: {name}**")
            st.table(details)
    
    return frame

def live_video_surveillance():
    """Initiates live video surveillance."""
    known_faces, known_names, criminal_details = load_criminal_database()
    cap = cv2.VideoCapture(0)
    
    stframe = st.empty()
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame = detect_criminal(frame, known_faces, known_names, criminal_details)
        stframe.image(frame, channels="BGR")
        
    cap.release()
    cv2.destroyAllWindows()

def main():
    st.title("Criminal Face Detection & Video Surveillance")
    
    option = st.sidebar.selectbox("Select Option", ["Register Criminal", "Detect Criminal (Image & Video)", "Live Surveillance"])
    
    if option == "Register Criminal":
        name = st.text_input("Name")
        age = st.text_input("Age")
        nationality = st.text_input("Nationality")
        crime_records = st.text_area("Crime Records")
        dob = st.text_input("Date of Birth (YYYY-MM-DD)")
        image_file = st.file_uploader("Upload Image", type=["jpg", "png"])
        
        if st.button("Register Criminal"):
            if name and age and nationality and crime_records and dob and image_file:
                folder_path = os.path.join("criminals", name)
                os.makedirs(folder_path, exist_ok=True)
                
                with open(os.path.join(folder_path, "details.json"), "w") as f:
                    json.dump({"name": name, "age": age, "nationality": nationality, "crime_records": crime_records, "dob": dob}, f)
                
                with open(os.path.join(folder_path, "image.jpg"), "wb") as f:
                    f.write(image_file.getbuffer())
                
                st.success("Criminal Registered Successfully!")
            else:
                st.error("All fields are required!")
    
    elif option == "Detect Criminal (Image & Video)":
        uploaded_file = st.file_uploader("Upload Image or Video", type=["jpg", "png", "mp4"])
        
        if uploaded_file:
            file_path = f"uploads/{uploaded_file.name}"
            os.makedirs("uploads", exist_ok=True)
            
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            known_faces, known_names, criminal_details = load_criminal_database()
            
            if uploaded_file.type.startswith("image"):
                frame = cv2.imread(file_path)
                frame = detect_criminal(frame, known_faces, known_names, criminal_details)
                st.image(frame, channels="BGR")
            elif uploaded_file.type.startswith("video"):
                cap = cv2.VideoCapture(file_path)
                stframe = st.empty()
                
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break
                    frame = detect_criminal(frame, known_faces, known_names, criminal_details)
                    stframe.image(frame, channels="BGR")
                
                cap.release()
                cv2.destroyAllWindows()
    
    elif option == "Live Surveillance":
        live_video_surveillance()

if __name__ == "__main__":
    main()
