import os
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()


model = ChatOpenAI(model="gpt-5.4-nano", temperature=0)


import pathlib
import requests


url = "https://storage.googleapis.com/benchmarks-artifacts/chinook/Chinook.db"
local_path = pathlib.Path("deep-research-agent/chinook.db")



# Downloading the database
if local_path.exists():
    print(f"{local_path} already exists, skipping download.")
else:
    response = requests.get(url, timeout=60)
    if response.status_code == 200:
        local_path.write_bytes(response.content)
        print(f"File downloaded and saved as {local_path}")
    else:
        print(f"Failed to download the file. Status code: {response.status_code}")



# Seeing the database tables by sqlite3
import sqlite3

con = sqlite3.connect("deep-research-agent/chinook.db")
cursor = con.cursor()

cursor.execute("SELECT name FROM sqlite_master WHERE type='table';") # lists the names of all user-created tables in your SQLite database
tables = [row[0] for row in cursor.fetchall() if not row[0].startswith("sqlite_")]

print("Dialect: sqlite")
print(f"Available tables: {tables}")

cursor.execute("SELECT * FROM artists LIMIT 5;")
print(f"Sample output: {cursor.fetchall()}")
con.close()


# Tools for the agent

from langchain.tools import tool


# Below are minimal tools for demonstration purposes.
# They are not intended to be secure or for production use.


# Lets the agent to see all the tables of the database
@tool
def sql_db_list_tables() -> str:
    """Input is an empty string, output is a comma-separated list of tables in the database."""

    con = sqlite3.connect("deep-research-agent/chinook.db")
    try:
        cursor = con.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = [row[0] for row in cursor.fetchall() if not row[0].startswith("sqlite_")]
        return ", ".join(tables)
    finally:
        con.close()


# Gives the agent info(table's blueprint) regarding the input tables in the database
@tool
def sql_db_schema(table_names: str) -> str:
    """Input to this tool is a comma-separated list of tables, output is the schema and sample rows for those tables.
    Be sure that the tables actually exist by calling sql_db_list_tables first!
    Example Input: table1, table2, table3"""

    # 1. Connect to the local database file
    con = sqlite3.connect("deep-research-agent/chinook.db")

    try:
        cursor = con.cursor()

        # 2. Safety Check: Get a list of ALL valid tables that actually exist in the database
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        valid_tables = [row[0] for row in cursor.fetchall() if not row[0].startswith("sqlite_")]
        results = []

        # 3. Process each table name provided in the input string (e.g., "customers, invoices")
        for table in table_names.split(","):
            table = table.strip()

            # If the user/AI requested a table that doesn't exist, log an error and skip it
            if table not in valid_tables:
                results.append(f"Error: table_names {{{table!r}}} not found in database")
                continue

            # 4. Fetch the original 'CREATE TABLE' blueprint string for this specific table
            cursor.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?;", (table,)) # ? protects from SQL injection attacks
            schema_row = cursor.fetchone() # getting table's blueprint

            if schema_row:
                # Add the raw blueprint string (e.g., "CREATE TABLE customers...") to our results list
                results.append(schema_row[0])

                try:
                    # 5. Security/Formatting: Safely escape the table name in case it contains spaces
                    quoted_table = '"' + table.replace('"', '""') + '"'

                    # 6. Fetch a sneak-peek of exactly 3 rows of data from the actual table
                    cursor.execute(f"SELECT * FROM {quoted_table} LIMIT 3;")
                    rows = cursor.fetchall()

                    if rows:
                        # Extract the column header names (e.g., ['id', 'name', 'country'])
                        col_names = [description[0] for description in cursor.description]

                        # Neatly format the headers and 3 sample rows separated by tabs (\t)
                        # and wrap them inside SQL comments (/* ... */) so the AI knows it's data, not code
                        results.append(
                            f"/*\n3 rows from {table} table:\n"
                            + "\t".join(col_names)
                            + "\n"
                            + "\n".join("\t".join(str(x) for x in row) for row in rows)
                            + "\n*/"
                        )
                except Exception as e:
                    # If reading the rows fails (e.g., corrupted table), record the error message instead of crashing
                    results.append(f"Error fetching sample rows: {e}")

        # 7. Combine all the schemas and data previews into one large text block separated by blank lines
        return "\n\n".join(results)
    finally:
        # 8. Clean Up: Always close the database connection when finished, even if something broke
        con.close()



# Lets the agent to execute a SQL query it generated
@tool
def sql_db_query(query: str) -> str:
    """Input to this tool is a detailed and correct SQL query, output is a result from the database.
    If the query is not correct, an error message will be returned.
    If an error is returned, rewrite the query, check the query, and try again.
    If you encounter an issue with Unknown column 'xxxx' in 'field list', use sql_db_schema to query the correct table fields."""


    con = sqlite3.connect("deep-research-agent/chinook.db")

    try:
        cursor = con.cursor()
        cursor.execute(query)
        res = cursor.fetchall()
        return str(res)
    except Exception as e:
        return f"Error: {e}"
    finally:
        con.close()



# Before giving final result of the query, agent has to double check it for common mistakes
@tool
def sql_db_query_checker(query: str) -> str:
    """Use this tool to double check if your query is correct before executing it.
    Always use this tool before executing a query with sql_db_query!"""

    trigger_prompt = """{query}
Double check the sqlite query above for common mistakes, including:
- Using NOT IN with NULL values
- Using UNION when UNION ALL should have been used
- Using BETWEEN for exclusive ranges
- Data type mismatch in predicates
- Properly quoting identifiers
- Using the correct number of arguments for functions
- Casting to the correct data type
- Using the proper columns for joins

If there are any of the above mistakes, rewrite the query. If there are no mistakes, just reproduce the original query.

Output the final SQL query only.

SQL Query: """.format(query=query)
    
    response = model.invoke(trigger_prompt)
    return response.text.strip()



tools = [sql_db_list_tables, sql_db_schema, sql_db_query, sql_db_query_checker]

for tool in tools:
    print(f"{tool.name}: {tool.description}\n")


# Official system prompt for the agent
system_prompt = """
You are an agent designed to interact with a SQL database.
Given an input question, create a syntactically correct {dialect} query to run,
then look at the results of the query and return the answer. Unless the user
specifies a specific number of examples they wish to obtain, always limit your
query to at most {top_k} results.

You can order the results by a relevant column to return the most interesting
examples in the database. Never query for all the columns from a specific table,
only ask for the relevant columns given the question.

You MUST double check your query before executing it. If you get an error while
executing a query, rewrite the query and try again.

DO NOT make any DML statements (INSERT, UPDATE, DELETE, DROP etc.) to the
database.

To start you should ALWAYS look at the tables in the database to see what you
can query. Do NOT skip this step.

Then you should query the schema of the most relevant tables.
""".format(
    dialect="sqlite",
    top_k=5,
)


# Initializing the agent with model, tools we created, and the system prompt
from langchain.agents import create_agent
from langchain_core.utils.uuid import uuid7
from langgraph.checkpoint.memory import InMemorySaver

agent = create_agent(
    model,
    tools,
    system_prompt=system_prompt,
    checkpointer=InMemorySaver()
)


# User input
question = "Which artist has the most albums?"


config = {"configurable": {"thread_id": str(uuid7())}}


# Unpack the stream directly to get AI message tokens
stream = agent.stream_events(
    {"messages": [{"role": "user", "content": question}]},
    config=config,
    version="v3",
)

for kind, item in stream.interleave("messages", "tool_calls"): # Give me whatever happens next, whether it is the AI typing a word (messages) 
    # or the AI invoking your SQL tool (tool_calls).


    if kind == "messages":

        # item.next:
        # This is a small stream chunk containing the next immediate token (word/character) or text block generated by the AI model. 
        # The code loops through this to print words one by one as they leave the AI's brain.
        for token in item.text:
            print(token, end="", flush=True) # flush = True: By default, Python waits for a full line (until a \n newline) before printing text 
            # to your screen. 
            # Setting flush=True forces Python to bypass the buffer and slam the text onto your terminal instantly. 
            # This is what creates the fluid, typewriter-like animation effect.
    
    elif kind == "tool_calls":

        # item.tool_name: The exact name of the tool the AI decided to invoke.
        # item.input: The arguments or parameters the AI is passing into that tool.
        print(f"\nTool call: {item.tool_name}({item.input})")

        # item.output_deltas: This streams the live response or progress data coming back out of the tool while it executes, chunk by chunk
        for delta in item.output_deltas:
            print(delta, end="", flush=True)
        
        # item.output: The final, complete result returned by the tool after it finishes running.
        print(f"\nTool result: {item.output}")



final_state = stream.output






