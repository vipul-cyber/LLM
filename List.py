l=[10,[20,30],40,50]

print(l[1][1])

l1=["apple","banana","cherry"]

for item in l1:
    print(item)

for item in l1:
    for char in item:
        print(char,end=" ")
    print()


messages = [SYSTEM_PROMPT]
messages.append({"role": "user", "content": user_goal})

for step in range(MAX_STEPS):
    resp = model.chat(messages, tools=TOOL_SCHEMAS)

    if resp.tool_call:
        result = run_tool(resp.tool_call)
        messages.append(resp.to_assistant_message())
        messages.append({"role": "tool", "tool_call_id": resp.id, "content": result})
        continue

    return resp.final_text
