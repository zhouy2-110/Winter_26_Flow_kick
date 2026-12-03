# Tips for using Git to both work locally and pull from / push to the GitHub server

a different edit, gasp!
## Getting ready to start
* Open VSCode/VSCodium
* File > Open Folder --> Flow-Kick
* Terminal > New Terminal (or drag up from bottom)
* Use `ls` to list contents of current folder, `cd` to change directory, `..` to move up a folder level
* Get to a folder level that contains the .py file I want to work with for ease of calling name only

## Starting work on a .py file
* To sync with contents on the Github server, pull them: `git pull` (this updates the content of the entire repository / folder)
* Note: the local folder that syncs with the repository on the server has some extra hidden files in it that make this work; you can see them by typing `ls -a`


## When you're done
* `git add <files>`
* `git commit -m "nice message"`
* `git push`

## Merge Conflict
* Stay calm!
* Go to each file with ! and decide which changes to keep
* `git add` each file with conflict
* `git commit -m` as usual
* `git push`

## Venvs
* Set up one in the first place: [Anya's Guide to Working with Python Virtual Environments](https://anyaevostinar.github.io/classes/257-w26/venv-guide)
* Activate: `source ~/.venvs/research_venv/bin/activate` 

## Pulling down fresh repo
If you are getting a repository on your computer in the first place, you want:

```
git clone <url>
```

Where `<url>` is the URL that you get from the GitHub Website
