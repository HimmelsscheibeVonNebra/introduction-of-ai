# Hill climbing on a bumpy landscape
# Imagine a row of 12 spots, each with a height. Hill climbing stands on one
# spot and keeps stepping to the higher neighbour. Where does it end up?
# It depends on where it starts, and that is the whole problem with it.

# %%
# The height of each spot, from position 0 (far left) to position 11 (far right).
HEIGHT = [2, 4, 6, 5, 3, 3, 3, 4, 7, 9, 8, 5]

# Draw the landscape: one row per spot, a longer bar means higher ground.
for position, h in enumerate(HEIGHT):
    print(f"position {position:2}  height {h}  {'#' * h}")


# %%
# Hill climbing: look at the neighbours (one step left, one step right), move to
# the higher one, and stop when no neighbour is higher than where we stand.
# Returns every position we stood on, in order.
def climb(position):
    path = [position]
    while True:
        here = HEIGHT[position]
        options = [p for p in (position - 1, position + 1) if 0 <= p < len(HEIGHT)]
        best = max(options, key=lambda p: HEIGHT[p])
        if HEIGHT[best] <= here:
            return path                  # no neighbour is higher: stop
        position = best
        path.append(position)


# %%
# Start from every position in turn and see where we stop.
top = max(HEIGHT)
winners = 0
for start in range(len(HEIGHT)):
    path = climb(start)
    end = path[-1]
    reached_top = HEIGHT[end] == top
    winners = winners + reached_top
    print(f"start {start:2}: path {path} -> stops at {end:2}, height {HEIGHT[end]}"
          f"{'  <- the highest point' if reached_top else ''}")
print(f"{winners} of {len(HEIGHT)} starts reach the highest point")

# %%
# Starts 0 to 5 get stuck. Starting anywhere from 0 to 4 we end up at position 2
# (height 6), a LOCAL maximum: every neighbour is lower, but it is not the best
# place. Start at 5 and we never move at all: both neighbours are exactly as
# high (a PLATEAU). Only starts 6 to 11 reach the true top at position 9.
# Try: change the height of position 7 to 2. Which starts reach the top now?
