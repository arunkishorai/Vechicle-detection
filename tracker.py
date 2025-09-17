import math

class EuclideanDistTracker:
    def __init__(self, distance_threshold=25):
        self.center_points = {}
        self.id_count = 0
        self.distance_threshold = distance_threshold
        self.previous_points = {}
        self.velocities = {}

    def update(self, objects_rect):
        objects_bbs_ids = []

        for rect in objects_rect:
            x, y, w, h = rect
            cx = (x + x + w) // 2
            cy = (y + y + h) // 2

            same_object_detected = False
            min_dist = float('inf')
            min_id = None

            for id, pt in self.center_points.items():
                # Predict next position based on velocity
                prev_pt = self.previous_points.get(id, pt)
                velocity = self.velocities.get(id, (0, 0))
                predicted_x = pt[0] + velocity[0]
                predicted_y = pt[1] + velocity[1]

                dist = math.hypot(cx - predicted_x, cy - predicted_y)

                if dist < self.distance_threshold and dist < min_dist:
                    min_dist = dist
                    min_id = id

            if min_id is not None:
                self.previous_points[min_id] = self.center_points[min_id]
                self.center_points[min_id] = (cx, cy)
                vx = cx - self.previous_points[min_id][0]
                vy = cy - self.previous_points[min_id][1]
                self.velocities[min_id] = (vx, vy)
                objects_bbs_ids.append([x, y, w, h, min_id])
                same_object_detected = True

            if not same_object_detected:
                self.center_points[self.id_count] = (cx, cy)
                self.previous_points[self.id_count] = (cx, cy)
                self.velocities[self.id_count] = (0, 0)
                objects_bbs_ids.append([x, y, w, h, self.id_count])
                self.id_count += 1

        new_center_points = {}
        new_previous_points = {}
        new_velocities = {}

        for obj_bb_id in objects_bbs_ids:
            _, _, _, _, object_id = obj_bb_id
            center = self.center_points[object_id]
            new_center_points[object_id] = center
            new_previous_points[object_id] = self.previous_points[object_id]
            new_velocities[object_id] = self.velocities[object_id]

        self.center_points = new_center_points.copy()
        self.previous_points = new_previous_points.copy()
        self.velocities = new_velocities.copy()

        return objects_bbs_ids
