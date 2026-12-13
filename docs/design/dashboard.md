# dashboard

### Step 1: Hosting a blank html page in the system

1. One train run owns one dashboard's lifetime, start it in **`TaskRunner.run()`**
2. Use a Ray actor to host the http server.

Let's implement this first. You add this server, and only hosting a blank html page with a single context "hello world". don't worry about anything else.

### Step 2: Designing a static html page

Let's fill this blanket page with a static page. At this stage we just ensure we have the correct layout, please don't worry about filling real data from the running rollout nodes just write some const fake data.

1. This html page is for providing a dashboard for reviewing all the trajectories that are currently being rolled out. Specifically, we don't take those finished trajectories into consideration(whether in eval stage or updating param stage). We just want to know the states of the currently running trajectories.
2. For each running trajectory, we provide a process bar on the page. The full length should be let's say 30 minutes. Use segments representing each turn of the model inference.
3. For the segments in the process bar, use different color representing running on different rollout node. A trajectory could be moved from on node to another, therefore it's possbile the segments in a process bar change color in times.
4. For each trajectory we would also provide a side window on the right side showing its details. Including the models output in the latest turn. But we only provide such details on the current turn, past turns is only a segment on the process bar.

Please don't add other components I didn't ask. Please keep thing as simple as we can. We shouldn't waste our effort in the fancy appearance, you know the best professors in CSAIL at MIT, they all have extremely simple personal pages.

### Step 3: Provide data source for html page
Before we fill "psrl/dashboard/index.html" with real data, we need to ensure that the system can provide necessary data source.
1. For each trajectory, we need to record the initial prompt(this might be long and need folding), trajectories ID, the start/end timestamp for each turns, serving rollout instance identity(a trajectory might switch to other node sometimes). We also need to keep the latest turn’s available content.
2. Expose get_running_trajectories() on each agent-loop worker. Return snapshots of active trajectories, removing them when then finished and went to the evaluating stage.

Notes:
`TrajectoryProgress` object is used for storing a traj. Both `PSRL_AgentLoopWorker` and `SessionState` holds `TrajectoryProgress` objects. The reason for this is that `PSRL_AgentLoopWorker` holds two path of inference: direct/session-based agent loops. The trajs for direct agent loops are completely hold by worker; The trajs for session-based loops are splited, turns are hold on state and must be read by "/control/trajectories" while other fields still stored on worker.

### Step 4: Read the real trajectories from rollout nodes.

Finnaly we can fill "psrl/dashboard/index.html" with real data.

1. We should proactively request data from each rollout node periodically. use 3 seconds as the interval.
2. We might need to render each runtime node as a unique color since a trajectory might switch to other node in different turns occasionnaly.

If you still have any blocking issues please report, otherwise start coding.
