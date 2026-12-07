# Questions the professors may ask, with short answers

Numbers come from the notebooks and the README. Say them the same way every time.

---

## 1. The problem and the data

**Q1. What exactly does your system do?**
Video in, "fall" or "no fall" out, plus the time of the alarm. The final demo works on a video file, a folder or a live camera.

**Q2. Why is fall detection hard?**
A fall is short (about 1 s) and rare, and it looks like normal actions: lying on a bed, sitting down fast, exercising on the floor. The camera, the room and the person also change.

**Q3. Describe URFD.**
70 videos (30 falls, 40 daily activities, ADL), 640×480 at 30 fps, with a label for every frame: not lying, falling, lying. Camera 0 at the side and camera 1 on the ceiling.

**Q4. Why did you add other datasets?**
URFD has only a few rooms and people. In notebook 09 a corner of the room *without the person* already gets 70/70, so a score on URFD alone can be a shortcut. GMDCSA-24 (160 videos) and CAUCAFall (100 videos) test new rooms and people.

**Q5. How do you avoid "cheating" in the evaluation?**
- Whole videos stay together: never frames of the same video in training and test.
- A **strict split** puts new people and rooms in the test (`video_groups.csv`).
- Cross-dataset tests: train on one or two datasets, test on another one.
- Thresholds are chosen on the training folds only, never on the test.

**Q6. Why macro F1 and not accuracy for the image scores?**
The three classes are unbalanced (most frames are "not lying"). Accuracy rewards always saying "not lying". Macro F1 gives each class the same weight.

**Q7. What is the difference between image level and video level?**
Image level: the posture of each frame. Video level: one decision per video (fall if an alarm happens). The user cares about the video level, so that is the final measure.

---

## 2. Part A: traditional methods

**Q8. How do you find the person before computing descriptors?**
Median background of the video, difference, threshold, opening + closing, largest region. It finds the person in 94% of the images and in 100% of fall images (notebook 03).

**Q9. Why not use YOLO or DeepLab for that?**
We tested both. DeepLabV3 gives a good box in 84% of CAUCAFall images (49% for the background method). YOLO finds only 54% of lying people (notebook 04). The deep ones are better but slower, and Part A had to stay classic.

**Q10. Explain HOG.**
Gradients of the image, a histogram of their directions in small cells, normalised by blocks. It describes the shape of the body (upright vs lying). Best result in Part A on videos: 0.857 (HOG + KNN).

**Q11. LBP? Colour histograms? SIFT?**
- LBP: compares each pixel with its neighbours → texture. 0.757–0.786 on videos.
- Colour histograms: best image scores in Part A, but they learn the room, not the fall (1.00 on URFD, chance level on the other datasets).
- SIFT: keypoint descriptors + bag of visual words. Dense SIFT 0.866 on images, weakest on videos.

**Q12. What is a bag of visual words?**
Cluster all descriptors with k-means (the "words"), then describe each image by how often each word appears. Here the vocabulary is learned on the training videos only.

**Q13. KNN vs SVM vs Random Forest: which is best and why?**
No single winner: it depends on the descriptor. KNN with HOG gave the best video score. SVM is often best on images. RF is robust but can memorise the room.

**Q14. Why did you test Canny, Sobel, ORB, Otsu (the lab techniques)?**
To compare the course labs with the method each one competes with:
- Canny/Sobel stay below HOG.
- ORB is faster than SIFT (0.66 vs 0.98 ms per crop) but much worse.
- Otsu is worse than the fixed threshold.

**Q15. What is the main lesson of Part A?**
A high score on URFD does not mean the method learned the fall. The room-corner test (70/70) proved the shortcut.

---

## 3. Part B: deep learning

**Q16. Which CNNs did you use and how?**
A small CNN, MobileNetV2, ResNet18 and ResNet50 on the person crops, pretrained on ImageNet and fine-tuned. They give better postures than Part A, but they overfit: about 0.99 in training and 0.66 on new scenes.

**Q17. What is transfer learning? Fine-tuning vs frozen?**
Start from weights learned on ImageNet. Fine-tuning retrains all the weights (11.2 million for ResNet18). Frozen keeps them fixed and trains only the last layer (1,539 numbers). Frozen was worse (macro F1 0.580 vs 0.628) and still overfitted.

**Q18. Why did the CNNs fail on new datasets?**
They look at the pixels, so they also learn the room and the light. Trained on URFD only, MobileNetV2 is at chance level on GMDCSA / CAUCAFall (0.51 / 0.50).

**Q19. Why skeletons?**
A skeleton (MediaPipe, 13 joints) is the same in every room: it removes the background, clothes and light. The model only sees how the body moves.

**Q20. What are the limits of MediaPipe?**
It finds the skeleton in 82% of the images, less when the person is lying or far away. On the ceiling camera it is often lost.

**Q21. Explain the state machine (rules).**
Fast drop of the body → lying → stays down for a while → alarm. No training. 30/30 falls with 6 false alarms (notebook 12). As a real-time alarm with a fair test: 19/30 falls in time, 7 false alarms (notebook 13).

**Q22. LSTM vs GNN: what is the difference?**
- The LSTM reads the skeleton as a sequence over time (1.5 s, 10 images per second).
- The GNN uses the joints as a graph (bones = links).

Both get 0.96 on URFD with new people. On new datasets the LSTM stays high and the GNN drops (CAUCAFall 0.82 vs 0.69).

**Q23. Why does the LSTM transfer best?**
It uses only the movement of the body over time, which is the same in every room. The image methods learn the room.

---

## 4. The final model and the demo

**Q24. What is the final model?**
The mean of 3 skeleton LSTMs trained on URFD, GMDCSA-24 and CAUCAFall (330 videos). It is one file of 0.37 MB plus MediaPipe.

**Q25. Why 3 LSTMs and not one?**
Averaging three trainings makes the score more stable: it depends less on the random start.

**Q26. Why such a high threshold (0.989)?**
It was chosen on 5 person folds to balance missed falls against false alarms. The score is smoothed and is very close to 1 during a fall, so a high threshold removes most false alarms.

**Q27. Final results?**
With people not used in training: 0.92 of the videos right, 143/159 falls caught in time, 13/171 daily activities with a false alarm.

**Q28. What causes the remaining false alarms?**
Sleeping or lying down fast, and exercising on the floor: the body really goes down quickly. Geometry alone cannot always tell this from a fall.

**Q29. Does it work in real time?**
Yes. It keeps 10 images per second and uses only past frames. The live mode was tested at about 17 images per second.

**Q30. What does `live_combo.py` add? (Adam)**
The LSTM score starts a check, and the alarm needs the person to stay down (lying or sitting on the floor) for 1 s. This removes alarms when the person is fine.

---

## 5. Critical questions

**Q31. Is a missed fall or a false alarm worse?**
A missed fall is worse (the person stays on the floor). But too many false alarms make people switch the system off, so both count. That is why we report both.

**Q32. Why not use the depth camera or the accelerometer of URFD?**
The depth baseline gets 67/70 (notebook 02), but it needs special sensors. We wanted an ordinary camera.

**Q33. What about privacy?**
The model only needs the skeleton. The image can be dropped right after MediaPipe, and everything runs on the computer, with no cloud.

**Q34. What if there are two people, or the person is hidden?**
Not handled well: the model follows one person, and a hidden body means no skeleton. This is a limit.

**Q35. What are the main limits?**
- The ceiling camera stays hard (at best 22/30 falls in time).
- Lying on a bed and exercising still cause false alarms.
- Each dataset has only 1–3 rooms.
- Falls are acted by young people onto mattresses, not real falls of elderly people.

**Q36. What would you do next?**
More real-world data, test on our home videos, follow several people, and add a check after the alarm (does the person get up?).

**Q37. Who did what?**
- Mahrane: Part A, CNNs, LSTM/GNN, the cross-dataset test, the final model and `detect.py`.
- Adam: the rule baseline B0, the real-time rule and pose-window classifiers (notebooks 13–14), YOLO (notebook 04), and the live demos.

(Adjust this together before the defence.)

**Q38. If you had to choose one method, which one and why?**
The skeleton LSTM: first or second in every test, 0.82–0.90 on datasets it never saw, small and real-time.
