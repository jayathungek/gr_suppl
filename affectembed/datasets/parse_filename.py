from pathlib import Path


def parse_ravdess_filename(filename):
    """
    Parse RAVDESS filename and extract emotion and actor information.
    
    Filename format: XX-XX-XX-XX-XX-XX-XX.ext
    Where:
    - Position 3: Emotion (01-08)
    - Position 7: Actor (01-24)
    """
    # Remove extension and split by dashes
    name_parts = Path(filename).stem.split('-')
    
    if len(name_parts) != 7:
        return None, None
    
    # Extract emotion (3rd position, index 2)
    emotion_code = name_parts[2]
    
    # Extract actor (7th position, index 6)
    actor_code = name_parts[6]
    
    emotion_code = int(emotion_code) - 1 # zero indexed
    # emotion_label = emotion_map[emotion_code]
    speaker_id = int(actor_code) - 1 
    
    return emotion_code, speaker_id


def parse_caves_filename(filename):
    """
    Parse CAVEfilename and extract emotion and actor information.
    
    Filename format: fmX_AV_X_X.mts or mX_AV_X_X.mts
    Where:
    - Position 1: Actor(1-5)
    - Position 2: Emotion(angry, disgust, fear, happy, neutral, sad, surprise)
    - Position 3: Utterance number
    """

    name_parts = Path(filename).stem.split('_')
    
    # Extract actor (7th position, index 6)
    actor_code = name_parts[0]
    mult = len(actor_code) - 1 # either 1 or 2 
    num = int(actor_code[-1]) - 1
    speaker_id = num * mult # male odd, female even
    
    # Map emotion codes to labels
    emotion_map = {
        "angry":      0, 
        "disgust":    1,   
        "fear":       2, 
        "happy":      3, 
        "neutral":    4,   
        "sad":        5, 
        "surprise":   6    
    }
    emotion_code = emotion_map[name_parts[2]]
    return emotion_code, speaker_id


def parse_enterface_filename(filename):
    """
    Parse eNTERFACE'05 filename and extract emotion and actor information.
    
    Filename format: sAA_BB_C.avi
    Where:
    A - actor number
    B - emotion label
    C - sentence, one of 5 possible 
    """

    name_parts = Path(filename).stem.split('_')
    actor_code = name_parts[0]
    speaker_id = int(actor_code) - 1000

    emotion_map = {
        "an" : 0,
        "sa" : 1,
        "di" : 2,
        "su" : 3,
        "ha" : 4,
        "fe" : 5,
    }
    emotion_code = emotion_map[name_parts[1]]
    return emotion_code, speaker_id


def parse_cremad_filename(filename):
    """
    Parse CREMA-D filename and extract emotion and actor information.
    Filename format: 10AA_BBB_CCC_XX.flv
    Where:
    A - actor number  upto 91
    B - sentence, one of 12 possible abbreviations
    C - emotion label
    X - emotion intensity
    """
    name_parts = Path(filename).stem.split('_')
    actor_code = name_parts[0]
    speaker_id = int(actor_code) - 1000
    emotion_map = {
        "ANG":0, 
        "DIS":1, 
        "FEA":2, 
        "HAP":3, 
        "NEU":4, 
        "SAD":5 
    }
    emotion_code = emotion_map[name_parts[2]]
    return emotion_code, speaker_id

    
def get_filename_parser(ds_name):
    if ds_name == "caves":
        return parse_caves_filename
    elif ds_name == "enterface":
        return parse_enterface_filename
    elif ds_name == "ravdess":
        return parse_ravdess_filename
    elif ds_name == "cremad":
        return parse_cremad_filename
    else:
        assert False, f"Parser for {ds_name} filenames not implemented"