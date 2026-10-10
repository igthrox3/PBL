# this is for vidio 
https://youtu.be/OssY5pzOyo0?si=iK3_7j23-ls7Ykk1
#we can refer github 
https://github.com/iamtheazizul/RL-Traffic.git

2) bro if u are copyin any repo do this becz they might have their own git so it iwll be difficult to get the code content when u import it  to ur local machine bro 
 # Remove it from index first
git rm --cached -f RL_signals  

# Delete the nested .git folder
rm -rf RL_signals/.git        
# Windows PowerShell:
# Remove-Item -Recurse -Force RL_signals/.git

# Now add everything normally
git add .
git commit -m "hi" 

if u want ot learn more about htis u can visit https://chat.deepseek.com/share/ozg1x9iouqq4v0n83a

3)if u want to enter the python environment sandbox then if the terminal is starting with PS then use :-
    .\.venv\Scripts\Activate.ps1 

    *if u want to create environment then you should type  :- python -m venv .venv 
    *if u want to exit the environment then type :- deactivate
