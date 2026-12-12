import os
import re
import subprocess

files=os.listdir('videos1')
for file in files:
    
    match = re.search(r'#(\d+)', file)

    
    tutorial_number = match.group(1)  # Returns '7' as a string
    file_name=file.split('_')[0]
    print(tutorial_number,file_name)
    subprocess.run(["ffmpeg","-i",f"videos/{file}",f"audios1/{tutorial_number}_{file_name}.mp3"])
            

    