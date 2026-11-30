# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2024 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

# Left/right permutation of the keypoints used by the flip data augmentation (keypoint i becomes keypoint swap_list[i]).
# These are the built-in presets. They can be overridden with `dataset.flip_indices` in the YAML file, which is
# required to use `random_flip` with another number of keypoints.
swap_list_dict = { 17:[0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15],
                   13:[0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11]}