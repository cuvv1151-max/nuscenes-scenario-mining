WITH annotated AS (
    SELECT sc.token AS scene_token, sc.name AS scene_name,
           s.token AS sample_token, s.timestamp, a.token AS annotation_token,
           c.name AS category_name, a.visibility_token
    FROM scene sc
    JOIN sample s ON s.scene_token = sc.token
    JOIN sample_annotation a ON a.sample_token = s.token
    JOIN instance i ON i.token = a.instance_token
    JOIN category c ON c.token = i.category_token
),
candidates AS (
    SELECT 'pedestrian_and_car_v1' AS rule, *
    FROM annotated
    WHERE category_name LIKE 'human.pedestrian.%' OR category_name = 'vehicle.car'
    UNION ALL
    SELECT 'low_visibility_pedestrian_v1' AS rule, *
    FROM annotated
    WHERE category_name LIKE 'human.pedestrian.%' AND visibility_token = '1'
)
SELECT rule, scene_token, scene_name, sample_token, timestamp,
       CONCAT_WS('|', SORT_ARRAY(COLLECT_SET(annotation_token))) AS annotation_tokens
FROM candidates
GROUP BY rule, scene_token, scene_name, sample_token, timestamp
HAVING rule = 'low_visibility_pedestrian_v1'
    OR (COUNT_IF(category_name = 'vehicle.car') > 0
        AND COUNT_IF(category_name LIKE 'human.pedestrian.%') > 0)
ORDER BY rule, scene_token, timestamp, sample_token
