### 1. Which approach won, and what does that tell you about when a classical method is still worth using?
The Classical method won. It acheved an accuracy of ~97% and the Transformer an accuracy of ~45%.
Either i did something wrong, or in this scenario and under this circumstances the classical approach performs better and requires less time.

Under the assumption i did something wrong, i would argue for the validity of the classic approach because it is most of the time faster and easier to train.
that would allow the model to be more easaly retrained when information changes (example the spam messages get more personal but contain AI written text)


### 2. What's in your Docker image that wouldn't be in a venv, and why does that matter for someone trying to reproduce your work?

for one the whole setup of the folder structure is contained with the files.
The venv would only contain the python enviroment, but not the code itself.

it also gives a "Hardware" base. Someone else can use the same "OS/Hardware" as i did.


### 3. One thing that broke, one thing that surprised you.
I was supprised for that the transfomer performed so bad, but i assume it is because it has not be trained / finetuned for this spesific task.

Also how long it took, was supriseing.

the most annoying issue i had, was that the package "transformes" needed a specific version "4.47.0" (issue resolved with Agent Assistent). That is also the reason why "pytorch" is part of the requiremnts.

also an interesting thing was that the notebooks folder was never mentioned.


