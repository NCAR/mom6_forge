# Topo Version Control

## Undo & Redo

To support the iterative editing process, we provide **undo and redo**
functionality across sessions. This requires maintaining a structured history,
stored inside a directory associated with your `Topo` object.

This folder contains:

1. The grid underlying the topo
2. The original blank topo
3. A permanent command history

```{figure} images/TopoLibrarySample.png
:align: center
:width: 500px

Layout of a `Topo` folder.
```

```{figure} images/TopoTempCommandHistory.png
:align: center
:width: 500px

Structure of the command history JSON file.
```

## How It Works

1. You create your `Topo` object, which initializes the four files above.
2. You make changes using `Topo` or `TopoEditor`.
3. Each change is added to history.
4. Each change is then **committed via Git**—this powers undo/redo.

## Topo Git Functionality and How to Use It

We use Git to implement undo/redo functionality inside the topo directory.

You can view the history with:

`git log`

The command history is a JSON file mapping commit SHAs to change
metadata. You can cross-reference the Git log with this JSON file to inspect
details of each edit.

We also support simple version-control actions:

- `topo.tcm.create_branch("branchname")` — create a branch  
- `topo.tcm.checkout("branchname")` — switch branches  
- `topo.tcm.tag("tagname")` — create a tag and save a `tagname_topog.nc` file  

Tags cannot be checked out (this can cause unexpected states).

Undo and redo:

- `topo.tcm.undo()`
- `topo.tcm.redo()`

These appear in the Git log as:

- `UNDO-<sha>`
- `REDO-<sha>`

Be careful not to undo your initial set-function!

```{warning}
Do **not** run Git commands inside this folder except for harmless commands like `git log`.
We manage the folder internally. External Git commands (like `git checkout`)
may break state management.
```

```{figure} images/TopoSampleGitLog.png
:align: center
:width: 500px

Example `git log` for a topo editing session.
```

## Nuances (Initialization, Naming, etc.)

Folders are named after the hash of the grid's `tlon` variable.  
This means that **any topo using the same grid** will share the same folder.

You can initialize `Topo` in three ways:

1. `Topo()` — creates an empty topo with the provided minimum depth
2. `Topo.from_version_control(path)` — loads a folder, applies saved history, and returns the reconstructed topo
3. `Topo.from_topo_file(file)` — loads a topo file and applies it on top of any existing changes in the folder

All of the git versioning (undo, redo, reset, checkout, tag, create branch) is handled by the TopoCommandManager, which can be accessed as the class variable "tcm". The code for this manager resides in the command_manager class. 
We would use straight git functions, but the topo file itself is handled independently of the commits. (In the future, expect this to use icechunk)
