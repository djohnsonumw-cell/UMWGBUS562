## What It Does
Time wasted on group preparation is time that could be spent on other critical tasks. In the mental health field, every minute counts because clinicians juggle multiple responsibilities throughout the day. There are many moving parts, and crises or unexpected demands can arise at any moment. These disruptions can delay planned tasks and create workflow challenges. Recovering that time matters because when days consistently go off track, stress and burnout increase, both of which are major contributors to turnover in the mental health profession. The group assistant tool assist clinicians with group preparation. With the group assistant, clinicians are able to send a request for custom group plans, activities, and psychoeducation activities. The group assistant is able to provide group ideas and/or create worksheets for the given requests. This assists with cutting down group preparation time which traditionally consists of brainstorming and researching. 

## Demo
A link to a 3-5 minute recorded demo (a narrated screen recording of your tool at work; you don't need to appear on camera), such as an unlisted YouTube or Loom video, or the video file itself saved in your capstone folder. Also include at least one image: a screenshot of your tool, or a diagram of how it works, saved in your capstone folder and shown on the page.

## How to Run
You need Python 3.13 and an Anthropic API key. These commands are for Windows PowerShell.

Install (once):

    git clone https://github.com/djohnsonumw-cell/UMWGBUS562.git
    cd UMWGBUS562
    py -3.13 -m venv .venv
    .venv\Scripts\python.exe -m pip install -r Capstone\requirements.txt

Give it your API key (in the same PowerShell window; never put the key in a file in the repo):

    $env:ANTHROPIC_API_KEY = "your-key-here"

Run the web page (opens http://127.0.0.1:8765 in your browser; only your computer can open it):

    .venv\Scripts\python.exe Capstone\web_app.py

Or chat in the terminal:

    .venv\Scripts\python.exe Capstone\group_assistant.py

Or ask one question:

    .venv\Scripts\python.exe Capstone\group_assistant.py --ask "Plan a 45-minute stress group for PHP"

Press Ctrl+C to stop. The first run takes longer: it builds the library search database and downloads Chroma's search model (about 80 MB). Worksheets it creates are saved in Capstone\outputs\worksheets\.