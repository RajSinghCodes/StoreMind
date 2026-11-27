
from src.analytics.footfall import LineCounter

counter = LineCounter(line_y=100)

# Person 1 starts above the line.
print(counter.update(
    boxes=[[20, 20, 60, 70]],
    track_ids=[1]
))

# The same person moves below the line.
print(counter.update(
    boxes=[[20, 110, 60, 160]],
    track_ids=[1]
))

print("Entries:", counter.entries)
print("Exits:", counter.exits)