import pandas as pd
from pathlib import Path

def write_objects_to_excel(filepath : str | Path, objects : dict, class_names):
    with pd.ExcelWriter(filepath, mode='w', engine='openpyxl') as writer:
        name_header = ["ID", "Class"]
        frame_header = ["Frame_ID", "X1", "Y1", "X2", "Y2"]

        for obj in objects.values():
            class_name = class_names[obj.class_id]
            df_name = pd.DataFrame([{"ID" : obj.track_id, "Class" : class_name}, {}], columns=name_header)
            df_name.to_excel(writer, sheet_name=f"{obj.track_id} {class_name}", index=False, header=name_header)

            frames_row = writer.sheets[f"{obj.track_id} {class_name}"].max_row
            df_frames = pd.DataFrame([{"Frame_ID" : frame_id, "X1" : x1, "Y1" : y1, "X2" : x2, "Y2" : y2}
                                      for frame_id, (x1, y1, x2, y2) in zip([position.frame_id for position in obj.positions],
                                                          [position.rectangle for position in obj.positions])], columns=frame_header)
            df_frames.to_excel(writer, sheet_name=f"{obj.track_id} {class_name}", index=False, header=frame_header, startrow=frames_row)

if __name__ == "__main__":
    pass