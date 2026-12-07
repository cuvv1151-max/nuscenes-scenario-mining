WITH objects AS (
    SELECT a.token, a.sample_token, c.name,
           GET(a.translation, 0) AS x, GET(a.translation, 1) AS y
    FROM sample_annotation a
    JOIN instance i ON a.instance_token = i.token
    JOIN category c ON i.category_token = c.token
    WHERE c.name = 'vehicle.car' OR c.name LIKE 'human.pedestrian.%'
),
pairs AS (
    SELECT p.sample_token, p.token AS pedestrian_token, c.token AS car_token,
           SQRT(POWER(p.x - c.x, 2) + POWER(p.y - c.y, 2)) AS distance_m
    FROM objects p JOIN objects c ON p.sample_token = c.sample_token
    WHERE p.name LIKE 'human.pedestrian.%' AND c.name = 'vehicle.car'
      AND p.x IS NOT NULL AND p.y IS NOT NULL
      AND c.x IS NOT NULL AND c.y IS NOT NULL
),
ranked AS (
    SELECT *, ROW_NUMBER() OVER (
        PARTITION BY sample_token ORDER BY distance_m, pedestrian_token, car_token
    ) AS pair_rank
    FROM pairs
)
SELECT sc.name AS scene_name, sc.token AS scene_token,
       s.token AS sample_token, s.timestamp,
       r.pedestrian_token, r.car_token, r.distance_m,
       r.distance_m < 5 AS within_5m,
       r.distance_m < 10 AS within_10m,
       r.distance_m < 15 AS within_15m
FROM ranked r
JOIN sample s ON r.sample_token = s.token
JOIN scene sc ON s.scene_token = sc.token
WHERE r.pair_rank = 1
