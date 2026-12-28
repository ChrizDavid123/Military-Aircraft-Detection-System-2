import splitfolders

# This takes your mixed images and labels and splits them 80/20
splitfolders.ratio("temp_source", output="aircraft_dataset", 
                   seed=1337, ratio=(.8, .2))