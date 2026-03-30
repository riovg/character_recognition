import cv2
import numpy as np
import insightface
import os
import json
from scipy.spatial.distance import cosine
from tqdm import tqdm
from datetime import datetime


BASE_MOVIES_PATH = "/home/rio/proyectos/character_recognition/movies"
RECOGNITION_THRESHOLD = 0.55 
IOU_THRESHOLD = 0.30 
MAX_MISSING_FRAMES = 25 


#Insightface model initialization 
arc_model = insightface.app.FaceAnalysis()
arc_model.prepare(ctx_id=0, det_size=(640, 640))


def adjust_low_light_brightness(frame):
    """Detects if the frame is too dark 
    and applies a gamma correction to brighten it up for better face detection."""
    avg = np.mean(frame)
    if avg < 50: 
        invGamma = 1.0 / 1.8
        table = np.array([((i / 255.0) ** invGamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
        return cv2.LUT(frame, table)
    return frame

def calculate_iou(box1, box2):
    x_left = max(box1[0], box2[0])
    y_top = max(box1[1], box2[1])
    x_right = min(box1[2], box2[2])
    y_bottom = min(box1[3], box2[3])
    if x_right < x_left or y_bottom < y_top: return 0.0
    intersection_area = (x_right - x_left) * (y_bottom - y_top)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    return intersection_area / float(area1 + area2 - intersection_area)

def get_master_embeddings(base_path):
    gallery = {}
    if not os.path.exists(base_path): return gallery
    for actor_name in os.listdir(base_path):
        actor_dir = os.path.join(base_path, actor_name)
        if not os.path.isdir(actor_dir): continue
        embeddings = []
        for img_name in os.listdir(actor_dir):
            img = cv2.imread(os.path.join(actor_dir, img_name))
            if img is None: continue
            faces = arc_model.get(img)
            if faces:
                faces = sorted(faces, key=lambda x: x.det_score, reverse=True)
                embeddings.append(faces[0].embedding)
        if embeddings:
            gallery[actor_name] = np.mean(embeddings, axis=0)
    return gallery


for movie_folder in os.listdir(BASE_MOVIES_PATH):
    movie_path = os.path.join(BASE_MOVIES_PATH, movie_folder)
    if not os.path.isdir(movie_path): continue

    actor_gallery = get_master_embeddings(os.path.join(movie_path, "cast"))
    if not actor_gallery: continue

    for file_name in os.listdir(movie_path):
        if file_name.endswith(".mp4") and not any(k in file_name for k in EXCLUDE_KEYWORDS):
            
            video_in_path = os.path.join(movie_path, file_name)
            video_out_path = os.path.join(movie_path, file_name.replace(".mp4", "_detection.avi"))
            json_cast_path = os.path.join(movie_path, file_name.replace(".mp4", "_detection.json"))
            json_extras_path = os.path.join(movie_path, file_name.replace(".mp4", "_detection_with_extras.json"))
            
            cap = cv2.VideoCapture(video_in_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            w_vid = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h_vid = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            out = cv2.VideoWriter(video_out_path, cv2.VideoWriter_fourcc(*'XVID'), fps, (w_vid, h_vid))

            active_tracks = []
            finished_tracks = []
            track_count = 0

            pbar = tqdm(total=total_frames, desc=f"Analyzing {file_name}")
            for frame_idx in range(total_frames):
                ret, frame = cap.read()
                if not ret or frame is None: break
                
                analysis_frame = adjust_low_light_brightness(frame)
                faces = arc_model.get(analysis_frame)
                
                frame_identities = [] 
                for face in faces:
                    curr_emb = face.embedding
                    best_id, best_dist = "Extra", 1.0
                    for actor_name, master_emb in actor_gallery.items():
                        dist = cosine(curr_emb, master_emb)
                        if dist < RECOGNITION_THRESHOLD and dist < best_dist:
                            best_dist, best_id = dist, actor_name
                    frame_identities.append({'id': best_id, 'dist': best_dist, 'face': face})

                frame_identities.sort(key=lambda x: x['dist'])
                assigned_names_this_frame = set()
                matched_indices = []

                for f_info in frame_identities:
                    face = f_info['face']
                    bbox = [int(b) for b in face.bbox]
                    current_identity = f_info['id']
                    
                    if current_identity != "Extra":
                        if current_identity in assigned_names_this_frame:
                            current_identity = "Extra"
                        else:
                            assigned_names_this_frame.add(current_identity)

                    best_iou, best_track_idx = 0, -1
                    for i, track in enumerate(active_tracks):
                        iou = calculate_iou(bbox, track['last_bbox'])
                        is_conflict = (track['name'] != "Extra" and current_identity != "Extra" and track['name'] != current_identity)
                        if iou > IOU_THRESHOLD and iou > best_iou and not is_conflict:
                            best_iou, best_track_idx = iou, i

                    if best_track_idx != -1:
                        active_tracks[best_track_idx].update({'last_bbox': bbox, 'missing_frames': 0})
                        active_tracks[best_track_idx]['history'][frame_idx] = (bbox, float(face.det_score))
                        
                        if active_tracks[best_track_idx]['name'] == "Extra" and current_identity != "Extra":
                            active_tracks[best_track_idx]['name'] = current_identity
                        matched_indices.append(best_track_idx)
                    else:
                        active_tracks.append({
                            'id': track_count, 'name': current_identity, 'last_bbox': bbox,
                            'history': {frame_idx: (bbox, float(face.det_score))}, 'missing_frames': 0
                        })
                        matched_indices.append(len(active_tracks)-1)
                        track_count += 1

                for i in range(len(active_tracks) - 1, -1, -1):
                    if i not in matched_indices:
                        active_tracks[i]['missing_frames'] += 1
                        if active_tracks[i]['missing_frames'] > MAX_MISSING_FRAMES:
                            finished_tracks.append(active_tracks.pop(i))
                pbar.update(1)
            
            pbar.close()
            finished_tracks.extend(active_tracks)

            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            pbar_write = tqdm(total=total_frames, desc="Writing Video & JSON")
            
            track_sequences = {} 

            for f_idx in range(total_frames):
                ret, frame = cap.read()
                if not ret or frame is None: break

                for track in finished_tracks:
                    if f_idx in track['history']:
                        bbox, det_score = track['history'][f_idx]
                        name = track['name']
                        t_id = track['id']
                        
                        # Definición de nombre idéntica para Video y JSON
                        display_name = f"{name}_{t_id}" if name == "Extra" else name
                        
                        x1, y1 = max(0, bbox[0]), max(0, bbox[1])
                        x2, y2 = min(w_vid, bbox[2]), min(h_vid, bbox[3])
                        
                        color = (0, 255, 0) if name != "Extra" else (0, 165, 255)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(frame, f"{display_name}", (x1, y1-10), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                        
                        # Guardar en el diccionario de secuencias
                        if display_name not in track_sequences:
                            track_sequences[display_name] = {"is_extra": (name == "Extra"), "steps": []}
                        
                        track_sequences[display_name]["steps"].append({
                            "x": (x1 / w_vid) * 100, 
                            "y": (y1 / h_vid) * 100,
                            "width": ((x2 - x1) / w_vid) * 100, 
                            "height": ((y2 - y1) / h_vid) * 100,
                            "frame": f_idx, 
                            "det_score": det_score, 
                            "time": f_idx / fps
                        })
                
                out.write(frame)
                pbar_write.update(1)
            
            # 3. GENERAR ARCHIVOS JSON
            def save_final_json(path, include_extras):
                results = []
                for label, data in track_sequences.items():
                    if not include_extras and data["is_extra"]:
                        continue
                    
                    # Asegurar orden cronológico
                    data["steps"].sort(key=lambda x: x["frame"])
                    
                    # El nombre en la taxonomía debe ser el nombre real (sin el _ID en caso de actores)
                    clean_name = label.split('_')[0] if "_" in label and data["is_extra"] else label

                    results.append({
                        "value": {
                            "sequence": data["steps"], 
                            "taxonomy": [[movie_folder, clean_name]]
                        },
                        "id": f"track_{label}",
                        "from_name": "actor_identity", 
                        "to_name": "video", 
                        "type": "taxonomy", 
                        "origin": "automated"
                    })
                
                structure = [{
                    "annotations": [{"result": results, "created_at": datetime.now().isoformat() + "Z"}],
                    "data": {"video": video_in_path}
                }]
                with open(path, 'w') as f:
                    json.dump(structure, f, indent=4)

            save_final_json(json_cast_path, include_extras=False)
            save_final_json(json_extras_path, include_extras=True)

            pbar_write.close()
            cap.release()
            out.release()
            print(f"Finalizado: {file_name}")