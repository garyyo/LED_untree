#!/usr/bin/env python3
import csv
import pandas as pd
import inspect
import pattern_containers

to_csv_kwargs = {"index": False, "quoting": csv.QUOTE_NONNUMERIC, "encoding": "utf-8"}



def gen_csv():
    commands = [
        {
            "class_name": name,
            "name": obj.name,
            "icon": obj.icon,
            "desc": obj.desc,
            "command": f"animation_test.py -c -o {name}"
        }
        for name, obj in inspect.getmembers(pattern_containers)
        if
        inspect.isclass(obj)
        and issubclass(obj, pattern_containers.AnimationContainer)
        and not issubclass(obj, pattern_containers.AnimationSequencer)
    ]
    commands += [
        {
            "class_name": name,
            "name": "~Sequence (" + " ".join(name.split("_")[0:-1]) + ")",
            "icon": "🧵",
            "desc": f"A sequence of animations",
            "command": f"animation_test.py -c -f {name}"
        }
        for name, obj in inspect.getmembers(pattern_containers)
        if inspect.isfunction(obj)
        and name.split("_")[-1] == "sequence"
    ]
    pd.DataFrame(commands).to_csv("commands.csv", **to_csv_kwargs)

    print("commands generated and stored in \"commands.csv\"")


if __name__ == '__main__':
    gen_csv()