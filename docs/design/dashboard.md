# dashboard

=== Step 1: hosting a blank html page in the system ===

1. One train run owns one dashboard's lifetime, start it in **`TaskRunner.run()`**
2. Use a Ray actor to host the http server.

Let's implement this first. You add this server, and only hosting a blank html page with a single context "hello world". don't worry about anything else.

=== Step 2: Designing a static html page ===

Let's fill this blanket page with a static page. At this stage we just ensure we have the correct layout, please don't worry about filling real data from the running rollout nodes just write some const fake data.

1. This html page is for providing a dashboard for reviewing all the trajectories that are currently being rolled out. Specifically, we don't take those finished trajectories into consideration(whether in eval stage or updating param stage). We just want to know the states of the currently running trajectories.
2. For each running trajectory, we provide a process bar on the page. The full length should be let's say 30 minutes. Use segments representing each turn of the model inference.
3. For the segments in the process bar, use different color representing running on different rollout node. A trajectory could be moved from on node to another, therefore it's possbile the segments in a process bar change color in times.
4. For each trajectory we would also provide a side window on the right side showing its details. a typicall trajectory is consists of multiple turns. each turn include four parts, internal reasoning, explain of thought, command, and result. But we only provide such details on the current turn, past turns is only a segment on the process bar.

Please don't add other components I didn't ask. Please keep thing as simple as we can. We shouldn't waste our effort in the fancy appearance, you know the best professors in CSAIL at MIT, they all have extremely simple personal pages.