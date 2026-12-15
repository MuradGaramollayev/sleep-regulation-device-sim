# Walkthrough

Plain-English notes for explaining this project in an interview.

## One-minute version

The paper describes a device that reads brain waves and plays sound to support sleep. I do not have the hardware, so this is a software model of the idea. One part is tested on real public data: recognising the sleep stage. The rest is a simulated control loop, and the most important piece there is the fail-safe that switches the sound off.

## Follow the code

1. `data.py`: cuts recordings into 30-second epochs and reads the expert labels.
2. `staging.py`: computes how much power each frequency band has. Deep sleep has strong delta waves, sleep spindles appear in the sigma band. Boosted trees make the decision.
3. `audio.py`: two tones, one for each ear, for example 197 and 203 Hz. The difference of 6 Hz is the beat.
4. `safety.py`: a state machine with RUN, HOLD and STOP.
5. `device.py`: connects everything.

## Questions to expect

**Why split by subject?** Epochs of one person look alike. If the same person is in training and test data, the result is too good.

**Why use only past epochs?** A device cannot see the future. Papers that use the following epochs as well often report higher numbers.

**Why is N1 so bad?** It is a transition stage. Human scorers also disagree most often on N1.

**Why boosted trees and not deep learning?** There are only 12 nights. The features have a clear meaning, so I can explain the decisions.

**Do binaural beats work?** The evidence is mixed. I do not claim an effect. The device idea would need a controlled study.

**What was real in the competition project?** Be precise here: this repository is a new simulation and not the version from 2025.
